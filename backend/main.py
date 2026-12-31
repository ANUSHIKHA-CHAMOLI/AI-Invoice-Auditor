"""Agent service: HTTP API, request bodies, and start-up wiring of every component.
"""

from __future__ import annotations

import logging
import os
import threading
import re
import sys
from pydantic import BaseModel, Field
from dataclasses import dataclass
from qdrant_client import QdrantClient
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from llm import Cache, LlmGateway, ModelCallError, ModelNotConfiguredError, RedisLlmCache, persona, render
from settings import ConfigurationError, Rules, Settings, get_rules, get_settings, reports_dir
from database import AuditRepository, Database, PostgresCheckpointSaver
from validation import ErpClient, InvalidCorrectionError, current_value, normalise_correction
from workflow import AuditWorkflow, InvoiceMonitor, Translator, render_html
from rag import RagPipeline, TriadEvaluator, VectorIndex
from extraction import SUPPORTED_SUFFIXES


# ============================================================================
# Request bodies for the agent API.
# ============================================================================

class CorrectionItem(BaseModel):
    field_name: str = Field(..., examples=["unit_price", "line_items[2].unit_price"])
    corrected_value: str


class CorrectionRequest(BaseModel):
    corrected_by: str = Field(..., min_length=1, max_length=128)
    corrections: list[CorrectionItem] = Field(..., min_length=1)
    comment: str | None = Field(default=None, max_length=2000)
    revalidate: bool = True


class NoteRequest(BaseModel):
    corrected_by: str = Field(..., min_length=1, max_length=128)
    comment: str = Field(..., min_length=1, max_length=2000)


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    invoice_id: str | None = None
    vendor: str | None = None


# ============================================================================
# Builds and owns the long-lived components of the agent.
#
# Start-up fails fast: if PostgreSQL, Redis, Qdrant or mock-erp cannot be
# reached, or the configuration is invalid, the process exits with a clear
# error instead of starting in a broken state.
# ============================================================================

logger = logging.getLogger("agent")


class StartupError(RuntimeError):
    pass


@dataclass
class Services:
    settings: Settings
    rules: Rules
    database: Database
    checkpoint_database: Database
    repository: AuditRepository
    cache: Cache
    erp: ErpClient
    gateway: LlmGateway
    index: VectorIndex
    workflow: AuditWorkflow
    monitor: InvoiceMonitor
    rag: RagPipeline

    def close(self) -> None:
        self.monitor.stop()
        self.checkpoint_database.close()
        self.database.close()


def _check(name: str, action) -> None:
    try:
        action()
    except Exception as exc:
        raise StartupError(f"{name} is not reachable or not usable: {exc}") from exc
    logger.info("%s: ok", name)


def build_services(settings: Settings) -> Services:
    _check("config/rules.yml", get_rules)
    rules = get_rules()
    report_folder = reports_dir()
    _check("prompts/prompts.yaml and personas.yaml", lambda: (persona("translator"), render("rag_rewrite", question="q", feedback="f")))
    _check("incoming folder", lambda: _require_dir(settings.incoming_dir, writable=False))
    _check(f"reports folder {report_folder}", lambda: _require_dir(report_folder, writable=True))

    database = Database(settings.db_url, pool_size=8)
    _check("PostgreSQL", database.ping)
    repository = AuditRepository(database)
    _check("audit schema", repository.apply_schema)

    checkpoint_database = Database(settings.checkpoint_db_url, pool_size=4, autocommit=True)
    checkpointer = PostgresCheckpointSaver(checkpoint_database)
    _check("LangGraph checkpoint tables", checkpointer.setup)

    cache = Cache(settings.redis_url)
    _check("Redis", cache.ping)
    erp = ErpClient(settings.erp_base_url)
    _check("mock-erp", erp.health)
    qdrant = QdrantClient(url=settings.qdrant_url, timeout=10, check_compatibility=False)

    gateway = LlmGateway(settings, RedisLlmCache(cache.client, settings.llm_cache_ttl_seconds))
    index = VectorIndex(qdrant, settings.qdrant_collection, gateway, repository)
    _check("Qdrant", index.ping)
    for role, model in gateway.status().as_dict().items():
        logger.info("model %-11s %s", role, model)

    workflow = AuditWorkflow(settings=settings, rules=rules, repository=repository, erp=erp, gateway=gateway,
                             translator=Translator(gateway, cache), index=index, checkpointer=checkpointer,
                             reports_dir=report_folder)
    monitor = InvoiceMonitor(settings.incoming_dir, repository, workflow, settings.monitor_poll_seconds)
    rag = RagPipeline(settings, gateway, index, cache, repository, TriadEvaluator(gateway, timeout_seconds=settings.llm_timeout_seconds))
    return Services(settings=settings, rules=rules, database=database, checkpoint_database=checkpoint_database,
                    repository=repository, cache=cache, erp=erp, gateway=gateway, index=index, workflow=workflow,
                    monitor=monitor, rag=rag)


def _require_dir(path, *, writable: bool) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist")
    if not os.access(path, os.R_OK | os.X_OK) or (writable and not os.access(path, os.W_OK)):
        raise PermissionError(f"{path} is not {'writable' if writable else 'readable'} by this process")


def sync_vector_index(services: Services) -> None:
    """Brings Qdrant in line with PostgreSQL after start-up.

    If the collection is empty while the audit trail has invoices (for example
    the Qdrant volume was lost), the index is rebuilt from PostgreSQL. Otherwise
    any invoice that was never indexed (for example because the embedding model
    was not configured at the time) is indexed now.
    """
    if not services.gateway.embeddings_configured:
        logger.info("Embedding model not configured; vector index sync skipped")
        return
    try:
        audited = services.repository.invoices_to_index(only_unindexed=False)
        if audited and services.index.point_count() == 0:
            logger.warning("Vector index is empty but %d invoices are audited; rebuilding from PostgreSQL", len(audited))
            logger.info("Rebuild finished: %s", services.index.rebuild())
            return
        for invoice_id in services.repository.invoices_to_index(only_unindexed=True):
            services.index.index_invoice(invoice_id)
    except Exception:
        logger.exception("Vector index sync failed; use POST /index/rebuild to retry")


def start_background_work(services: Services) -> None:
    threading.Thread(target=sync_vector_index, args=(services,), name="index-sync", daemon=True).start()
    if services.settings.monitor_enabled:
        services.monitor.start()


# ============================================================================
# Agent service: runs the audit workflow and exposes it over HTTP on port 8000.
# ============================================================================

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")



class _SkipHealthChecks(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "GET /health" not in record.getMessage()


def _configure_logging(level: str) -> None:
    logging.basicConfig(level=level, stream=sys.stdout, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "botocore", "urllib3", "groq"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").addFilter(_SkipHealthChecks())


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging("INFO")
    try:
        settings = get_settings()
        _configure_logging(settings.log_level)
        services = build_services(settings)
    except (StartupError, ConfigurationError) as exc:
        logger.critical("Start-up aborted: %s", exc)
        raise
    app.state.services = services
    start_background_work(services)
    logger.info("Agent ready")
    yield
    services.close()


app = FastAPI(title="AI Invoice Auditor · Agent", version="1.0.0", lifespan=lifespan)


def _services() -> Services:
    return app.state.services


def _invoice_or_404(invoice_id: str) -> dict:
    try:
        record = _services().repository.invoice_record(invoice_id)
    except Exception:  # malformed UUID
        record = None
    if record is None:
        raise HTTPException(status_code=404, detail="Invoice not found")
    return record


# ------------------------------------------------------------------- health
@app.get("/health")
def health() -> JSONResponse:
    services = _services()
    checks = {}
    for name, probe in (("postgres", services.repository.ping), ("redis", services.cache.ping),
                        ("qdrant", services.index.ping), ("mock_erp", services.erp.health)):
        try:
            probe()
            checks[name] = "ok"
        except Exception as exc:
            checks[name] = f"error: {exc}"
    essential_ok = all(checks[name] == "ok" for name in ("postgres", "qdrant", "mock_erp"))
    status = "ok" if essential_ok and checks["redis"] == "ok" else ("degraded" if essential_ok else "unavailable")
    body = {
        "status": status,
        "dependencies": checks,
        "models": services.gateway.status().as_dict(),
        "monitor": {"enabled": services.settings.monitor_enabled, "running": services.monitor.alive,
                    "last_scan_at": services.monitor.last_scan_at},
    }
    return JSONResponse(body, status_code=200 if essential_ok else 503)


# ------------------------------------------------------------------- intake
@app.post("/invoices/upload", status_code=201)
async def upload_invoice(file: UploadFile = File(...)) -> dict:
    """Saves an uploaded invoice into the incoming folder; the monitor picks it up from there."""
    original = Path(file.filename or "invoice").name
    suffix = Path(original).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type '{suffix}'. Use PDF, DOCX, PNG, JPG or TIFF.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 20 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="File is empty.")

    incoming = _services().settings.incoming_dir
    stem = _SAFE_NAME.sub("_", Path(original).stem).strip("._") or "invoice"
    target = incoming / f"{stem}{suffix}"
    counter = 1
    while target.exists():
        counter += 1
        target = incoming / f"{stem}_{counter}{suffix}"
    temporary = target.with_name(target.name + ".part")  # ignored by the monitor until renamed
    try:
        temporary.write_bytes(content)
        temporary.rename(target)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not write to the incoming folder: {exc}") from exc
    return {"file_name": target.name, "message": "Saved to the incoming folder; it will be processed within a few seconds."}


@app.post("/monitor/scan")
async def scan_now() -> dict:
    handled = await run_in_threadpool(_services().monitor.scan_once)
    return {"files_handled": handled}


@app.post("/files/{event_id}/retry")
async def retry_file(event_id: int) -> dict:
    try:
        event = await run_in_threadpool(_services().monitor.retry, event_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File event not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {key: str(value) if value is not None else None for key, value in event.items()}


# ---------------------------------------------------------- human in the loop
@app.post("/invoices/{invoice_id}/corrections", status_code=201)
async def submit_corrections(invoice_id: str, request: CorrectionRequest) -> dict:
    _invoice_or_404(invoice_id)
    services = _services()
    extracted = services.repository.extracted_invoice(invoice_id)
    normalised = []
    for item in request.corrections:
        try:
            normalised.append((item.field_name, normalise_correction(item.field_name, item.corrected_value)))
        except InvalidCorrectionError as exc:
            raise HTTPException(status_code=422, detail=f"{item.field_name}: {exc}") from exc

    feedback_ids = []
    for field_name, value in normalised:
        original = current_value(extracted, field_name)
        feedback_ids.append(services.repository.insert_feedback(
            invoice_id, feedback_type="correction", corrected_by=request.corrected_by, field_name=field_name,
            original_value=None if original is None else str(original), corrected_value=value, comment=request.comment,
        ))
    result = {"feedback_ids": feedback_ids}
    if request.revalidate:
        result["revalidation"] = await _revalidate(invoice_id)
    return result


@app.post("/invoices/{invoice_id}/notes", status_code=201)
def add_note(invoice_id: str, request: NoteRequest) -> dict:
    _invoice_or_404(invoice_id)
    feedback_id = _services().repository.insert_feedback(invoice_id, feedback_type="note", corrected_by=request.corrected_by,
                                                          comment=request.comment)
    return {"feedback_id": feedback_id}


@app.post("/invoices/{invoice_id}/revalidate")
async def revalidate(invoice_id: str) -> dict:
    _invoice_or_404(invoice_id)
    return await _revalidate(invoice_id)


async def _revalidate(invoice_id: str) -> dict:
    state = await run_in_threadpool(_services().workflow.revalidate, invoice_id)
    return {key: state.get(key) for key in ("run_number", "recommendation", "validation_status", "index_status")}


@app.get("/invoices/{invoice_id}/report.html", response_class=HTMLResponse)
def report_html(invoice_id: str) -> HTMLResponse:
    _invoice_or_404(invoice_id)
    latest = _services().repository.latest_report(invoice_id)
    if latest is None:
        raise HTTPException(status_code=404, detail="No report yet")
    path = latest["report_html_path"]
    if path and Path(path).is_file():
        return FileResponse(path, media_type="text/html")
    return HTMLResponse(render_html(latest["report"], _services().rules.reporting))  # rebuilt from the database copy


@app.get("/invoices/{invoice_id}/report.json")
def report_json(invoice_id: str) -> dict:
    _invoice_or_404(invoice_id)
    latest = _services().repository.latest_report(invoice_id)
    if latest is None:
        raise HTTPException(status_code=404, detail="No report yet")
    return latest["report"]


# --------------------------------------------------------------------- RAG
@app.post("/query")
async def ask(request: QuestionRequest) -> dict:
    if request.invoice_id:
        _invoice_or_404(request.invoice_id)
    try:
        return await run_in_threadpool(_services().rag.ask, request.question, invoice_id=request.invoice_id, vendor=request.vendor)
    except ModelNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ModelCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/index/rebuild")
async def rebuild_index() -> dict:
    services = _services()
    if not services.gateway.embeddings_configured:
        raise HTTPException(status_code=503, detail="Embedding model not configured.")
    return await run_in_threadpool(services.index.rebuild)
