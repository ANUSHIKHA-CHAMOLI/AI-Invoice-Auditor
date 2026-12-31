"""Audit workflow: language detection, translation, reporting, the LangGraph audit graph and the folder monitor.
"""

from __future__ import annotations

import re
import logging
import json
import threading
import hashlib
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from html import escape
from typing import Any, TypedDict
from datetime import UTC, date, datetime
from pathlib import Path
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from llm import Cache, LlmGateway, ModelCallError, ModelNotConfiguredError, ModelRole, cache_key, messages, parse_json_object
from settings import ReportingRules, Rules, Settings
from database import AuditRepository, Finding, ParsedInvoice, Recommendation, Severity, ValidationStatus
from validation import ErpClient, LlmLineMatcher, apply_corrections, validate_against_erp, validate_invoice_data
from extraction import InvoiceParser, extract_text, is_supported
from rag import VectorIndex


# ============================================================================
# Offline language detection by function-word frequency.
#
# The provided requirements contain no language-detection package, so the
# detector counts very common function words ("the", "und", "de", ...) for each
# supported language. Invoices are short and full of numbers and codes, so only
# alphabetic words are considered. Unsupported languages fall back to
# "unknown", which the translation step treats as "translate to be safe".
# ============================================================================

_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
MIN_HITS = 3

FUNCTION_WORDS: dict[str, set[str]] = {
    "en": {"the", "and", "of", "to", "for", "with", "on", "in", "is", "this", "by", "from", "invoice", "total", "date",
           "quantity", "price", "description", "amount", "due", "tax", "subtotal", "item", "unit", "order", "street", "no"},
    "de": {"der", "die", "das", "und", "mit", "für", "von", "zu", "ist", "den", "dem", "nicht", "ein", "eine", "auf",
           "rechnung", "rechnungsnummer", "rechnungsdatum", "bestellnummer", "menge", "preis", "gesamt", "gesamtbetrag",
           "zwischensumme", "mwst", "beschreibung", "artikelcode", "zahlbar", "innerhalb", "tagen", "deutschland"},
    "es": {"el", "la", "los", "las", "de", "del", "y", "en", "por", "para", "con", "un", "una", "factura", "fecha",
           "pedido", "referencia", "cantidad", "precio", "descripción", "código", "iva", "total", "españa", "cajas"},
    "fr": {"le", "la", "les", "des", "et", "en", "pour", "avec", "du", "une", "facture", "montant", "quantité", "prix",
           "date", "commande", "tva", "désignation"},
    "it": {"il", "lo", "gli", "le", "di", "e", "per", "con", "una", "fattura", "data", "importo", "quantità", "prezzo",
           "ordine", "iva", "totale", "descrizione"},
    "pt": {"o", "os", "as", "de", "do", "da", "e", "em", "para", "com", "uma", "fatura", "data", "valor", "quantidade",
           "preço", "pedido", "descrição"},
    "nl": {"de", "het", "een", "en", "van", "voor", "met", "op", "factuur", "datum", "bedrag", "aantal", "prijs",
           "bestelling", "btw", "omschrijving", "totaal"},
}


@dataclass(frozen=True)
class DetectedLanguage:
    code: str           # ISO 639-1 code, or "unknown"
    confidence: float   # share of function-word hits that belong to the chosen language, 0..1


def _scores(text: str) -> Counter[str]:
    words = [word.lower() for word in _WORD.findall(text)]
    counts: Counter[str] = Counter()
    for word in words:
        for language, vocabulary in FUNCTION_WORDS.items():
            if word in vocabulary:
                counts[language] += 1
    return counts


def detect_language(text: str) -> DetectedLanguage:
    counts = _scores(text)
    total = sum(counts.values())
    if total < MIN_HITS:
        return DetectedLanguage(code="unknown", confidence=0.0)
    language, hits = counts.most_common(1)[0]
    return DetectedLanguage(code=language, confidence=round(hits / total, 3))


def english_share(text: str) -> float:
    """How much of the recognisable vocabulary is English, 0..1 (1.0 when nothing is recognisable)."""
    counts = _scores(text)
    total = sum(counts.values())
    return 1.0 if total < MIN_HITS else round(counts["en"] / total, 3)


# ============================================================================
# Translation Agent: detects the source language and translates to English.
#
# Confidence is the lower of two independent signals: the model's own
# confidence, and how much of the output's recognisable vocabulary is English. A
# translation that comes back still partly German cannot score highly just
# because the model claimed it did well.
#
# Results are cached in Redis under translation:{sha256(language, text)} so an
# identical document is never translated twice.
# ============================================================================

logger = logging.getLogger(__name__)

LANGUAGE_NAMES = {
    "en": "English", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "unknown": "the source language",
}
MAX_CHUNK_CHARS = 2500
TRANSLATION_CACHE_TTL_SECONDS = 30 * 24 * 3600


@dataclass(frozen=True)
class TranslationResult:
    status: str  # not_required | translated | unavailable | failed
    text: str | None
    confidence: float | None
    note: str | None = None

    def as_dict(self) -> dict:
        return {"status": self.status, "text": self.text, "confidence": self.confidence, "note": self.note}


def _chunks(text: str) -> list[str]:
    chunks, current = [], ""
    for line in text.splitlines(keepends=True):
        if current and len(current) + len(line) > MAX_CHUNK_CHARS:
            chunks.append(current)
            current = ""
        current += line
    if current:
        chunks.append(current)
    return chunks


class Translator:
    def __init__(self, gateway: LlmGateway, cache: Cache) -> None:
        self._gateway = gateway
        self._cache = cache

    def translate(self, text: str, language: DetectedLanguage) -> TranslationResult:
        if language.code == "en":
            return TranslationResult(status="not_required", text=None, confidence=1.0)
        if language.code == "unknown" and not self._gateway.is_configured(ModelRole.TRANSLATION):
            # Too few recognisable words to tell; without a model there is nothing more to do.
            return TranslationResult(status="not_required", text=None, confidence=None,
                                     note="Language could not be identified from the text.")

        key = cache_key("translation", language.code, text)
        if (cached := self._cache.get_json(key)) is not None:
            return TranslationResult(**cached)

        source_name = LANGUAGE_NAMES.get(language.code, language.code)
        translated_parts: list[str] = []
        confidences: list[float] = []
        try:
            for chunk in _chunks(text):
                part, confidence = self._translate_chunk(chunk, source_name)
                translated_parts.append(part)
                confidences.append(confidence)
        except ModelNotConfiguredError as exc:
            return TranslationResult(status="unavailable", text=None, confidence=None, note=str(exc))
        except ModelCallError as exc:
            logger.warning("Translation failed: %s", exc)
            return TranslationResult(status="failed", text=None, confidence=None, note=str(exc))

        result = TranslationResult(status="translated", text="\n".join(translated_parts).strip(), confidence=round(min(confidences), 3))
        self._cache.set_json(key, result.as_dict(), TRANSLATION_CACHE_TTL_SECONDS)
        return result

    def _translate_chunk(self, chunk: str, source_name: str) -> tuple[str, float]:
        response = self._gateway.complete(
            ModelRole.TRANSLATION,
            messages("translator", "translate", source_language=source_name, text=chunk),
            max_tokens=4000,
        )
        try:
            payload = parse_json_object(response)
            translation = str(payload["translation"]).strip()
            model_confidence = float(payload.get("confidence", 0.0))
        except (ModelCallError, KeyError, TypeError, ValueError):
            # The model ignored the JSON instruction; keep its text but do not trust its quality.
            translation, model_confidence = response.strip(), 0.5
        model_confidence = min(max(model_confidence, 0.0), 1.0)
        return translation, min(model_confidence, english_share(translation))


# ============================================================================
# HTML audit report, rendered with the standard library.
#
# Every value from the invoice is escaped: report content comes from untrusted
# vendor documents. Sections follow rules.yml > reporting switches.
# ============================================================================

DECISIONS = {"approve": "Approve", "review": "Manual review", "reject": "Reject"}

_STYLE = """
:root { --ink:#1e2933; --muted:#5d6873; --line:#dde2e6; --soft:#f0f2f4; --approve:#2e6a4e; --review:#94650a; --reject:#a3322c; }
* { box-sizing: border-box; }
body { margin:0; background:#fff; color:var(--ink); font:14px/1.5 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
main { max-width: 920px; margin: 0 auto; padding: 40px 24px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; font-weight: 600; }
h2 { font-size: 15px; color: var(--muted); margin: 32px 0 10px; font-weight: 600; }
.sub { color: var(--muted); }
.verdict { display:flex; gap:24px; align-items:baseline; flex-wrap:wrap; margin: 24px 0 8px; padding: 16px 20px; background: var(--soft); border-radius: 6px; }
.verdict strong { font-size: 18px; }
.approve { color: var(--approve); } .review { color: var(--review); } .reject { color: var(--reject); }
table { width:100%; border-collapse: collapse; }
th, td { text-align:left; padding: 7px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: 12px; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
dl { display:grid; grid-template-columns: 180px 1fr; gap: 6px 16px; margin: 0; }
dt { color: var(--muted); } dd { margin: 0; }
.sev { font-size: 12px; font-weight: 600; }
.sev-high { color: var(--reject); } .sev-medium { color: var(--review); } .sev-low { color: var(--muted); }
ul { margin: 0; padding-left: 18px; }
footer { margin-top: 48px; color: var(--muted); font-size: 12px; }
"""


def _e(value: Any, empty: str = "—") -> str:
    return empty if value is None or value == "" else escape(str(value))


def _table(headers: list[tuple[str, bool]], rows: list[list[tuple[str, bool]]]) -> str:
    head = "".join(f'<th class="num">{h}</th>' if numeric else f"<th>{h}</th>" for h, numeric in headers)
    body = "".join("<tr>" + "".join(f'<td class="num">{c}</td>' if numeric else f"<td>{c}</td>" for c, numeric in row) + "</tr>"
                   for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _list(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{_e(item)}</li>" for item in items) + "</ul>"


def render_html(report: dict[str, Any], reporting: ReportingRules) -> str:
    invoice, language, file = report["invoice"], report["language"], report["file"]
    decision = report["recommendation"]
    parts: list[str] = []

    summary = report["discrepancy_summary"]
    verdict_detail = f"Validation {_e(report['validation_status'])}"
    if reporting.include_discrepancy_summary:
        verdict_detail += (f" · {summary['total']} discrepancies ({summary['high']} high, {summary['medium']} medium, "
                           f"{summary['low']} low) · {len(report['missing_fields'])} missing fields")
    parts.append(
        f"<h1>{_e(invoice.get('invoice_number'), 'Invoice without number')}</h1>"
        f'<div class="sub">{_e(invoice.get("vendor_name"), "Unknown vendor")} · {_e(file["name"])} · '
        f"run {report['run']['number']} ({_e(report['run']['trigger'])})</div>"
        f'<div class="verdict"><strong class="{_e(decision)}">{DECISIONS.get(decision, _e(decision))}</strong>'
        f'<span class="sub">{verdict_detail}</span></div><p>{_e(report["summary"])}</p>'
    )

    facts = [
        ("Invoice date", _e(invoice.get("invoice_date"))), ("Purchase order", _e(invoice.get("po_number"))),
        ("Currency", _e(invoice.get("currency"))), ("Subtotal", _e(invoice.get("subtotal_amount"))),
        ("Tax", _e(invoice.get("tax_amount")) + (f" ({_e(invoice['tax_rate_pct'])}%)" if invoice.get("tax_rate_pct") else "")),
        ("Total", _e(invoice.get("total_amount"))), ("Source language", _e(language.get("source_language"))),
    ]
    if reporting.include_translation_confidence:
        confidence = language.get("translation_confidence")
        facts.append(("Translation confidence",
                      (f"{confidence:.3f}" if confidence is not None else "—") + f" ({_e(language.get('translation_status'))})"))
    extraction = _e(file.get("extraction_method"))
    if file.get("ocr_confidence") is not None:
        extraction += f", OCR confidence {_e(file['ocr_confidence'])}"
    facts.append(("Extraction", extraction))
    parts.append("<h2>Invoice</h2><dl>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in facts) + "</dl>")

    parts.append("<h2>Line items</h2>")
    if invoice.get("line_items"):
        parts.append(_table(
            [("#", False), ("Item code", False), ("Description", False), ("Qty", True), ("Unit price", True), ("Line total", True)],
            [[(str(i["line_number"]), False), (_e(i.get("item_code")), False), (_e(i.get("description")), False),
              (_e(i.get("quantity")), True), (_e(i.get("unit_price")), True), (_e(i.get("line_total")), True)]
             for i in invoice["line_items"]],
        ))
    else:
        parts.append('<p class="sub">No line items were identified.</p>')

    if reporting.include_discrepancy_summary:
        parts.append("<h2>Discrepancies</h2>")
        rows = []
        for d in report["discrepancies"]:
            reference = (f'{_e(d["erp_value"])} <span class="sub">ERP</span>' if d.get("erp_value")
                         else f'{_e(d["expected_value"])} <span class="sub">computed</span>' if d.get("expected_value") else "—")
            deviation = f"{float(d['deviation_pct']):.2f}%" if d.get("deviation_pct") is not None else "—"
            field = _e(d["field_name"]) + (f" (line {d['line_number']})" if d.get("line_number") else "")
            rows.append([(f'<span class="sev sev-{_e(d["severity"])}">{_e(d["severity"])}</span>', False), (_e(d["message"]), False),
                         (field, False), (_e(d.get("invoice_value")), False), (reference, False), (deviation, True)])
        parts.append(_table([("Severity", False), ("Check", False), ("Field", False), ("Invoice", False), ("Reference", False),
                             ("Deviation", True)], rows) if rows else '<p class="sub">None.</p>')

    parts.append("<h2>Missing fields</h2>" + (_list(report["missing_fields"]) if report["missing_fields"] else '<p class="sub">None.</p>'))
    if report["notes"]:
        parts.append("<h2>Notes</h2>" + _list(report["notes"]))
    if report["corrections_applied"]:
        parts.append("<h2>Auditor corrections applied</h2>" + _table(
            [("Field", False), ("Extracted", False), ("Corrected", False), ("By", False), ("When", False)],
            [[(_e(c["field_name"]), False), (_e(c.get("original_value")), False), (_e(c["corrected_value"]), False),
              (_e(c["corrected_by"]), False), (_e(c["corrected_at"]), False)] for c in report["corrections_applied"]],
        ))

    parts.append(f'<footer>Invoice ID {_e(report["invoice_id"])} · checksum {_e(file["checksum"][:16])}… · '
                 f'generated {_e(report["generated_at"])} · summary by {_e(report["summary_source"])}</footer>')
    title = escape(str(invoice.get("invoice_number") or file["name"]))
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>Audit report · {title}</title><style>{_STYLE}</style></head><body><main>{''.join(parts)}</main></body></html>")


# ============================================================================
# Reporting Agent: recommendation, summary and report documents.
#
# The recommendation is computed from the findings by fixed rules taken from
# config/rules.yml > validation_policies. The LLM only writes the human-readable
# summary; if no reasoning model is configured, a rule-based summary is used
# and marked as such.
# ============================================================================


ARITHMETIC_RULES = {"line_total_mismatch", "subtotal_mismatch", "tax_mismatch", "total_mismatch"}
CURRENCY_RULES = {"unsupported_currency"}
_ACTION_RANK = {"approve": 0, "flag": 1, "manual_review": 1, "reject": 2}


def _action_for(finding: Finding, rules: Rules) -> str:
    if finding.rule_code in ARITHMETIC_RULES:
        return rules.policies.total_mismatch
    if finding.rule_code in CURRENCY_RULES:
        return rules.policies.invalid_currency
    return "manual_review" if finding.severity in (Severity.MEDIUM, Severity.HIGH) else "approve"


def decide(findings: list[Finding], missing_fields: list[str], business_completed: bool, rules: Rules) -> tuple[Recommendation, ValidationStatus]:
    """Maps findings to an action using rules.yml policies. "flag" and "manual_review" both send the
    invoice to a human; "reject" rejects it. Low-severity findings are informational."""
    actions = [_action_for(finding, rules) for finding in findings]
    if missing_fields:
        actions.append(rules.policies.missing_field)
    if not business_completed:
        actions.append("manual_review")
    worst = max((_ACTION_RANK[action] for action in actions), default=0)
    recommendation = (Recommendation.APPROVE, Recommendation.REVIEW, Recommendation.REJECT)[worst]

    if recommendation == Recommendation.REJECT or any(finding.severity == Severity.HIGH for finding in findings):
        status = ValidationStatus.FAILED
    elif recommendation == Recommendation.APPROVE:
        status = ValidationStatus.PASSED
    else:
        status = ValidationStatus.PARTIAL
    return recommendation, status


def rule_based_summary(recommendation: Recommendation, findings: list[Finding], missing_fields: list[str], notes: list[str]) -> str:
    if recommendation == Recommendation.APPROVE:
        return "All completeness, arithmetic and ERP checks passed; the invoice can be approved."
    reasons = [finding.message for finding in sorted(findings, key=lambda f: f.severity != Severity.HIGH)[:3]]
    if missing_fields:
        reasons.append("Missing fields: " + ", ".join(missing_fields[:6]) + ("…" if len(missing_fields) > 6 else ""))
    if not reasons and notes:
        reasons.append(notes[0])
    verdict = "Rejected" if recommendation == Recommendation.REJECT else "Manual review required"
    return f"{verdict}. " + " ".join(reasons)


class ReportWriter:
    def __init__(self, gateway: LlmGateway, reports_dir: Path, reporting: ReportingRules) -> None:
        self._gateway = gateway
        self._reports_dir = reports_dir
        self._reporting = reporting

    def summarise(self, invoice: ParsedInvoice, recommendation: Recommendation, status: ValidationStatus,
                  findings: list[Finding], missing_fields: list[str], notes: list[str]) -> tuple[str, str]:
        fallback = rule_based_summary(recommendation, findings, missing_fields, notes)
        if not self._gateway.is_configured(ModelRole.REASONING):
            return fallback, "rules"
        lines = [f"- [{f.severity.value}] {f.message}" for f in findings]
        lines += [f"- [missing] {name}" for name in missing_fields]
        lines += [f"- [note] {note}" for note in notes]
        try:
            text = self._gateway.complete(ModelRole.REASONING, messages(
                "auditor", "report_summary",
                invoice_number=invoice.invoice_number or "(unknown)", vendor_name=invoice.vendor_name or "(unknown)",
                po_number=invoice.po_number or "(none)", total_amount=invoice.total_amount or "(unknown)",
                currency=invoice.currency or "", recommendation=recommendation.value, validation_status=status.value,
                findings="\n".join(lines) or "- none",
            ), max_tokens=300)
            return text.strip(), "llm"
        except (ModelCallError, ModelNotConfiguredError) as exc:
            logger.warning("Summary generation failed, using rule-based summary: %s", exc)
            return fallback, "rules"

    def build(self, *, invoice_id: str, run_number: int, trigger: str, file_name: str, file_checksum: str,
              extraction: dict[str, Any], language: dict[str, Any], invoice: ParsedInvoice, recommendation: Recommendation,
              status: ValidationStatus, summary: str, summary_source: str, findings: list[Finding],
              missing_fields: list[str], notes: list[str], erp_snapshot: dict[str, Any], corrections: list[dict[str, Any]]) -> dict[str, Any]:
        severity_counts = Counter(f.severity.value for f in findings)
        return {
            "report_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "invoice_id": invoice_id,
            "run": {"number": run_number, "trigger": trigger},
            "file": {"name": file_name, "checksum": file_checksum, **extraction},
            "language": language,
            "invoice": invoice.model_dump(mode="json", exclude={"extras"}),
            "recommendation": recommendation.value,
            "validation_status": status.value,
            "summary": summary,
            "summary_source": summary_source,
            "discrepancy_summary": {
                "total": len(findings),
                "high": severity_counts.get("high", 0),
                "medium": severity_counts.get("medium", 0),
                "low": severity_counts.get("low", 0),
            },
            "discrepancies": [f.model_dump(mode="json") for f in findings],
            "missing_fields": missing_fields,
            "notes": notes,
            "erp": erp_snapshot,
            "corrections_applied": corrections,
        }

    def write_files(self, report: dict[str, Any]) -> tuple[str | None, str | None]:
        """Writes JSON and HTML report files. The database copy is the system of record,
        so a file-system failure is logged and does not fail the audit."""
        folder = self._reports_dir / report["invoice_id"]
        stem = f"run-{report['run']['number']:03d}"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            json_path = folder / f"{stem}.json"
            html_path = folder / f"{stem}.html"
            json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            html_path.write_text(render_html(report, self._reporting), encoding="utf-8")
        except OSError as exc:
            logger.error("Could not write report files for %s: %s", report["invoice_id"], exc)
            return None, None
        return str(json_path), str(html_path)


# ============================================================================
# The audit workflow as a LangGraph state machine.
#
#     ingest:      extract -> translate -> parse -> apply_corrections -> validate_data
#                  -> validate_business -> report -> index
#     revalidate:  load_extracted -> apply_corrections -> validate_data -> ... -> index
#
# State is checkpointed to PostgreSQL (schema `langgraph`) after every step, so
# a run that fails half way can be resumed from its last completed step. The
# state holds only JSON-safe values; large text stays in the audit tables.
# ============================================================================



class AuditState(TypedDict, total=False):
    mode: str  # ingest | revalidate
    invoice_id: str
    file_name: str
    file_path: str
    checksum: str
    extraction: dict[str, Any]
    language: dict[str, Any]
    invoice: dict[str, Any]            # values as extracted
    effective_invoice: dict[str, Any]  # values validated in this run (extracted + corrections)
    corrections_applied: list[dict[str, Any]]
    data_result: dict[str, Any]
    business_result: dict[str, Any]
    run_number: int
    recommendation: str
    validation_status: str
    index_status: str


class AuditWorkflow:
    def __init__(self, *, settings: Settings, rules: Rules, repository: AuditRepository, erp: ErpClient,
                 gateway: LlmGateway, translator: Translator, index: VectorIndex, checkpointer: BaseCheckpointSaver,
                 reports_dir: Path) -> None:
        self._settings = settings
        self._rules = rules
        self._repository = repository
        self._erp = erp
        self._gateway = gateway
        self._translator = translator
        self._index = index
        self._parser = InvoiceParser(rules.currency_symbols, rules.dates.accepted_formats)
        self._reports = ReportWriter(gateway, reports_dir, rules.reporting)
        self._invoice_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self.graph = self._build(checkpointer)

    # --------------------------------------------------------------- entry
    def ingest(self, *, invoice_id: str, file_path: Path, checksum: str) -> AuditState:
        state: AuditState = {"mode": "ingest", "invoice_id": invoice_id, "file_name": file_path.name,
                             "file_path": str(file_path), "checksum": checksum}
        with self._lock_for(invoice_id):
            return self.graph.invoke(state, self._config(f"invoice-{invoice_id}"))

    def resume(self, invoice_id: str) -> AuditState:
        """Continues an interrupted ingest run from its last checkpoint."""
        with self._lock_for(invoice_id):
            return self.graph.invoke(None, self._config(f"invoice-{invoice_id}"))

    def revalidate(self, invoice_id: str) -> AuditState:
        with self._lock_for(invoice_id):
            run_number = self._repository.next_run_number(invoice_id)
            state: AuditState = {"mode": "revalidate", "invoice_id": invoice_id}
            return self.graph.invoke(state, self._config(f"invoice-{invoice_id}-run-{run_number}"))

    def has_pending_steps(self, invoice_id: str) -> bool:
        """True when an ingest run for this invoice stopped part-way and can be resumed."""
        snapshot = self.graph.get_state(self._config(f"invoice-{invoice_id}"))
        return bool(snapshot.values) and bool(snapshot.next)

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def _lock_for(self, invoice_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._invoice_locks.setdefault(invoice_id, threading.Lock())

    # --------------------------------------------------------------- graph
    def _build(self, checkpointer: BaseCheckpointSaver):
        graph = StateGraph(AuditState)
        graph.add_node("extract", self._extract)
        graph.add_node("translate", self._translate)
        graph.add_node("parse", self._parse)
        graph.add_node("load_extracted", self._load_extracted)
        graph.add_node("apply_corrections", self._apply_corrections)
        graph.add_node("validate_data", self._validate_data)
        graph.add_node("validate_business", self._validate_business)
        graph.add_node("report", self._report)
        graph.add_node("index", self._index_invoice)

        graph.add_conditional_edges(START, lambda state: state["mode"], {"ingest": "extract", "revalidate": "load_extracted"})
        graph.add_edge("extract", "translate")
        graph.add_edge("translate", "parse")
        graph.add_edge("parse", "apply_corrections")
        graph.add_edge("load_extracted", "apply_corrections")
        graph.add_edge("apply_corrections", "validate_data")
        graph.add_edge("validate_data", "validate_business")
        graph.add_edge("validate_business", "report")
        graph.add_edge("report", "index")
        graph.add_edge("index", END)
        return graph.compile(checkpointer=checkpointer)

    # --------------------------------------------------------------- nodes
    def _extract(self, state: AuditState) -> AuditState:
        extracted = extract_text(Path(state["file_path"]), self._settings.ocr_languages)
        self._repository.insert_invoice(
            invoice_id=state["invoice_id"], file_name=state["file_name"], file_path=state["file_path"],
            checksum=state["checksum"], extraction_method=extracted.method, ocr_confidence=extracted.ocr_confidence,
            raw_text=extracted.text, page_count=extracted.page_count,
        )
        logger.info("Extracted %s via %s (%d chars)", state["file_name"], extracted.method, len(extracted.text))
        return {"extraction": {"extraction_method": extracted.method, "ocr_confidence": extracted.ocr_confidence,
                               "page_count": extracted.page_count}}

    def _translate(self, state: AuditState) -> AuditState:
        record = self._repository.invoice_record(state["invoice_id"])
        detected = detect_language(record["raw_extracted_text"])
        translation = self._translator.translate(record["raw_extracted_text"], detected)
        self._repository.save_translation(state["invoice_id"], source_language=detected.code,
                                          language_confidence=detected.confidence, translation=translation.as_dict())
        logger.info("Language %s (%.2f); translation %s", detected.code, detected.confidence, translation.status)
        return {"language": _language_summary(detected, translation.as_dict())}

    def _parse(self, state: AuditState) -> AuditState:
        record = self._repository.invoice_record(state["invoice_id"])
        parsed = self._parser.parse(record["raw_extracted_text"], language=state["language"]["source_language"])
        self._repository.save_parsed_fields(state["invoice_id"], parsed)
        return {"invoice": parsed.model_dump(mode="json")}

    def _load_extracted(self, state: AuditState) -> AuditState:
        record = self._repository.invoice_record(state["invoice_id"])
        if record is None:
            raise KeyError(f"Invoice {state['invoice_id']} not found")
        parsed = self._repository.extracted_invoice(state["invoice_id"])
        language = {
            "source_language": record["source_language"],
            "language_confidence": _float(record["language_confidence"]),
            "translation_status": record["translation_status"],
            "translation_confidence": _float(record["translation_confidence"]),
            "translation_note": None,
        }
        if record["translation_status"] in {"unavailable", "failed"}:
            # The translation could not be produced at intake (no model, or a model error); try again now.
            detected = DetectedLanguage(code=record["source_language"], confidence=_float(record["language_confidence"]) or 0.0)
            translation = self._translator.translate(record["raw_extracted_text"], detected)
            if translation.status == "translated":
                self._repository.save_translation(state["invoice_id"], source_language=detected.code,
                                                  language_confidence=detected.confidence, translation=translation.as_dict())
            language = _language_summary(detected, translation.as_dict())
        return {
            "file_name": record["file_name"], "file_path": record["file_path"], "checksum": record["file_checksum"],
            "extraction": {"extraction_method": record["extraction_method"], "ocr_confidence": _float(record["ocr_confidence"]),
                           "page_count": (record["extracted_raw"] or {}).get("page_count", 1)},
            "language": language,
            "invoice": parsed.model_dump(mode="json"),
        }

    def _apply_corrections(self, state: AuditState) -> AuditState:
        corrections = self._repository.corrections(state["invoice_id"])
        effective, applied = apply_corrections(ParsedInvoice.model_validate(state["invoice"]), corrections)
        return {"effective_invoice": effective.model_dump(mode="json"), "corrections_applied": applied}

    def _validate_data(self, state: AuditState) -> AuditState:
        invoice = ParsedInvoice.model_validate(state["effective_invoice"])
        language = state["language"]
        result = validate_invoice_data(
            invoice, self._rules, today=date.today(),
            duplicate_invoice_ids=self._repository.duplicate_invoice_ids(invoice.invoice_number, invoice.vendor_name, state["invoice_id"]),
            ocr_confidence=state["extraction"].get("ocr_confidence"),
            translation={"status": language["translation_status"], "confidence": language["translation_confidence"],
                         "note": language.get("translation_note")},
        )
        return {"data_result": {"findings": [f.model_dump(mode="json") for f in result.findings],
                                "missing_fields": result.missing_fields, "notes": result.notes}}

    def _validate_business(self, state: AuditState) -> AuditState:
        invoice = ParsedInvoice.model_validate(state["effective_invoice"])
        result = validate_against_erp(invoice, self._rules, self._erp, LlmLineMatcher(self._gateway))
        return {"business_result": {"completed": result.completed, "findings": [f.model_dump(mode="json") for f in result.findings],
                                    "notes": result.notes, "erp_snapshot": result.erp_snapshot}}

    def _report(self, state: AuditState) -> AuditState:
        invoice = ParsedInvoice.model_validate(state["effective_invoice"])
        data, business = state["data_result"], state["business_result"]
        findings = [Finding.model_validate(f) for f in data["findings"] + business["findings"]]
        notes = data["notes"] + business["notes"] + list(invoice.extras.get("parse_notes", []))
        recommendation, status = decide(findings, data["missing_fields"], business["completed"], self._rules)
        summary, summary_source = self._reports.summarise(invoice, recommendation, status, findings, data["missing_fields"], notes)

        run_number = self._repository.next_run_number(state["invoice_id"])
        trigger = "initial" if state["mode"] == "ingest" else "revalidation"
        report = self._reports.build(
            invoice_id=state["invoice_id"], run_number=run_number, trigger=trigger, file_name=state["file_name"],
            file_checksum=state["checksum"], extraction=state["extraction"], language=state["language"], invoice=invoice,
            recommendation=recommendation, status=status, summary=summary, summary_source=summary_source, findings=findings,
            missing_fields=data["missing_fields"], notes=notes, erp_snapshot=business["erp_snapshot"],
            corrections=state.get("corrections_applied", []),
        )
        json_path, html_path = self._reports.write_files(report)
        self._repository.save_run(state["invoice_id"], run_number=run_number, trigger=trigger, report=report, findings=findings,
                                  effective_values=state["effective_invoice"], json_path=json_path, html_path=html_path)
        logger.info("Invoice %s run %d: %s (%s)", state["invoice_id"], run_number, recommendation.value, status.value)
        return {"run_number": run_number, "recommendation": recommendation.value, "validation_status": status.value}

    def _index_invoice(self, state: AuditState) -> AuditState:
        if not self._gateway.embeddings_configured:
            return {"index_status": "skipped: embedding model not configured"}
        try:
            chunks = self._index.index_invoice(state["invoice_id"])
        except Exception as exc:  # the audit record is already safe in PostgreSQL; indexing can be retried
            logger.error("Indexing %s failed: %s", state["invoice_id"], exc)
            return {"index_status": f"failed: {exc}"}
        return {"index_status": f"indexed {chunks} chunks"}


def _language_summary(detected: DetectedLanguage, translation: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_language": detected.code,
        "language_confidence": detected.confidence,
        "translation_status": translation["status"],
        "translation_confidence": translation["confidence"],
        "translation_note": translation["note"],
    }


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


# ============================================================================
# Invoice Monitor Agent: watches the incoming folder and routes new files.
#
# Polling is used instead of filesystem events because inotify events are not
# delivered reliably through Docker bind mounts on macOS and Windows hosts.
#
# Every detected file is recorded in audit.file_events, including duplicates,
# unsupported types and failures. Duplicates are recognised by SHA-256 content
# checksum, so a renamed copy of an audited invoice is never audited twice.
# ============================================================================


# A file modified more recently than this may still be being copied in.
SETTLE_SECONDS = 2.0
_IGNORED_PREFIXES = (".", "~$")
_IGNORED_SUFFIXES = (".part", ".tmp", ".crdownload")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class InvoiceMonitor:
    def __init__(self, incoming_dir: Path, repository: AuditRepository, workflow: AuditWorkflow, poll_seconds: float) -> None:
        self._incoming = incoming_dir
        self._repository = repository
        self._workflow = workflow
        self._poll_seconds = poll_seconds
        self._seen: set[tuple[str, int, int]] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._scan_lock = threading.Lock()
        self.last_scan_at: float | None = None

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="invoice-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=30)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        logger.info("Monitoring %s every %.0fs", self._incoming, self._poll_seconds)
        self.recover_interrupted()
        while not self._stop.is_set():
            try:
                self.scan_once()
            except Exception:
                logger.exception("Monitor scan failed")
            self._stop.wait(self._poll_seconds)

    # -------------------------------------------------------------- scanning
    def scan_once(self) -> int:
        """Processes every new file in the incoming folder. Returns the number of files handled."""
        handled = 0
        with self._scan_lock:
            for path in sorted(self._incoming.iterdir()):
                if self._stop.is_set():
                    break
                if not path.is_file() or path.name.startswith(_IGNORED_PREFIXES) or path.name.endswith(_IGNORED_SUFFIXES):
                    continue
                stat = path.stat()
                signature = (str(path), stat.st_mtime_ns, stat.st_size)
                if signature in self._seen or time.time() - stat.st_mtime < SETTLE_SECONDS:
                    continue
                self._handle(path, stat.st_size)
                self._seen.add(signature)
                handled += 1
            self.last_scan_at = time.time()
        return handled

    def _handle(self, path: Path, size: int) -> None:
        checksum = sha256_of(path)
        if self._repository.file_event_seen(str(path), checksum):
            return  # already recorded on an earlier scan or before a restart

        common = {"file_name": path.name, "file_path": str(path), "checksum": checksum, "size": size}
        if not is_supported(path):
            self._repository.record_file_event(**common, status="unsupported", error=f"Unsupported file type '{path.suffix}'")
            logger.info("Skipped unsupported file %s", path.name)
            return
        if existing := self._repository.invoice_id_for_checksum(checksum):
            self._repository.record_file_event(**common, status="duplicate", invoice_id=existing)
            logger.info("Skipped %s: identical content already audited as %s", path.name, existing)
            return

        invoice_id = str(uuid.uuid4())
        event_id = self._repository.record_file_event(**common, status="processing", invoice_id=invoice_id)
        self._process(event_id, lambda: self._workflow.ingest(invoice_id=invoice_id, file_path=path, checksum=checksum))

    def _process(self, event_id: int, run) -> None:
        try:
            state = run()
        except Exception as exc:
            logger.exception("Processing failed for file event %s", event_id)
            self._repository.finish_file_event(event_id, status="failed", error=f"{type(exc).__name__}: {exc}")
            return
        self._repository.finish_file_event(event_id, status="processed", invoice_id=state["invoice_id"])

    # -------------------------------------------------------------- recovery
    def retry(self, event_id: int) -> dict:
        """Retries a failed file: resumes its checkpointed workflow, or re-ingests the file."""
        event = self._repository.file_event(event_id)
        if event is None:
            raise KeyError(event_id)
        if event["status"] != "failed":
            raise ValueError(f"Only failed files can be retried (status is '{event['status']}').")

        invoice_id = str(event["invoice_id"]) if event["invoice_id"] else str(uuid.uuid4())
        path = Path(event["file_path"])
        new_event = self._repository.record_file_event(
            file_name=event["file_name"], file_path=event["file_path"], checksum=event["file_checksum"],
            size=event["file_size_bytes"], status="processing", invoice_id=invoice_id,
        )
        if self._workflow.has_pending_steps(invoice_id):
            self._process(new_event, lambda: self._workflow.resume(invoice_id))
        elif path.exists():
            # No usable checkpoint: run the workflow again; the extract step is idempotent per invoice_id.
            self._process(new_event, lambda: self._workflow.ingest(invoice_id=invoice_id, file_path=path, checksum=event["file_checksum"]))
        else:
            self._repository.finish_file_event(new_event, status="failed", error="File is no longer in the incoming folder.")
        return self._repository.file_event(new_event)

    def recover_interrupted(self) -> None:
        """Files left 'processing' by a crash or restart are resumed from their last checkpoint."""
        for row in self._repository.query("SELECT id FROM audit.file_events WHERE status = 'processing' ORDER BY id"):
            self._repository.finish_file_event(row["id"], status="failed", error="Interrupted by a restart; retrying.")
            logger.info("Recovering interrupted file event %s", row["id"])
            try:
                self.retry(row["id"])
            except Exception:
                logger.exception("Recovery of file event %s failed", row["id"])
