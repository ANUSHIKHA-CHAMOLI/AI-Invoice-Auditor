"""Data layer: domain models, the audit schema, PostgreSQL access and the LangGraph checkpointer.
"""

from __future__ import annotations

import psycopg
import json
import random
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any, ClassVar
from pydantic import BaseModel, Field
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from psycopg.rows import dict_row
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from psycopg.types.json import Jsonb
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, ChannelVersions, Checkpoint, CheckpointMetadata, CheckpointTuple, WRITES_IDX_MAP, get_checkpoint_id, get_checkpoint_metadata


# ============================================================================
# Domain models shared by the workflow steps.
#
# Money and quantities are Decimal end to end; model_dump(mode="json") turns
# them into strings for the LangGraph state, so no value passes through float.
# ============================================================================

class LineItem(BaseModel):
    line_number: int
    item_code: str | None = None
    description: str | None = None
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    line_total: Decimal | None = None


class ParsedInvoice(BaseModel):
    invoice_number: str | None = None
    invoice_date: date | None = None
    vendor_name: str | None = None
    po_number: str | None = None
    currency: str | None = None
    subtotal_amount: Decimal | None = None
    tax_rate_pct: Decimal | None = None
    tax_amount: Decimal | None = None
    total_amount: Decimal | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    # Format-specific leftovers and parsing notes; stored as JSONB.
    extras: dict[str, Any] = Field(default_factory=dict)

    HEADER_FIELDS: ClassVar[tuple[str, ...]] = (
        "invoice_number", "invoice_date", "vendor_name", "po_number", "currency",
        "subtotal_amount", "tax_rate_pct", "tax_amount", "total_amount",
    )
    LINE_FIELDS: ClassVar[tuple[str, ...]] = ("item_code", "description", "quantity", "unit_price", "line_total")


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CheckSource(StrEnum):
    DATA = "data"
    BUSINESS = "business"


class Finding(BaseModel):
    """One discrepancy or quality issue. Becomes one row in audit.discrepancies."""

    check_source: CheckSource
    rule_code: str
    field_name: str
    severity: Severity
    message: str
    line_number: int | None = None
    invoice_value: str | None = None
    erp_value: str | None = None
    expected_value: str | None = None
    deviation_pct: Decimal | None = None


class Recommendation(StrEnum):
    APPROVE = "approve"
    REVIEW = "review"
    REJECT = "reject"


class ValidationStatus(StrEnum):
    PASSED = "passed"
    PARTIAL = "partial"
    FAILED = "failed"


# ============================================================================
# Pooled PostgreSQL connections.
#
# SQLAlchemy owns the connection pool (size, pre-ping, recycling). Callers get
# the underlying psycopg connection, so queries are plain parameterised SQL and
# psycopg types such as Jsonb work directly.
# ============================================================================

class Database:
    def __init__(self, url: URL, *, pool_size: int = 5, autocommit: bool = False) -> None:
        self._engine = create_engine(url, pool_size=pool_size, max_overflow=pool_size, pool_pre_ping=True,
                                     isolation_level="AUTOCOMMIT" if autocommit else None,
                                     connect_args={"connect_timeout": 5})

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        """A psycopg connection with dict rows; commits on success, rolls back on error."""
        pooled = self._engine.raw_connection()
        conn: psycopg.Connection = pooled.driver_connection
        conn.row_factory = dict_row
        try:
            yield conn
            if not conn.autocommit:
                conn.commit()
        except BaseException:
            if not conn.autocommit:
                conn.rollback()
            raise
        finally:
            pooled.close()  # returns the connection to the pool

    def ping(self) -> None:
        with self.connection() as conn:
            conn.execute("SELECT 1")

    def close(self) -> None:
        self._engine.dispose()


# ============================================================================
# All reads and writes of the audit schema. The agent is its only writer.
# ============================================================================

def _jsonb(value: Any) -> Jsonb:
    return Jsonb(json.loads(json.dumps(value, default=str)))


# The audit schema: owned by the agent and applied idempotently at start-up.
AUDIT_SCHEMA_SQL = """
-- Audit trail: the durable system of record for every invoice decision.
-- Owned by the agent service and applied idempotently at agent start-up.
--
-- Design rules enforced here:
--   * the invoice file itself is never stored, only its path and checksum
--   * raw extracted text is kept, so the vector index can be rebuilt without re-reading files
--   * line items and discrepancies are rows, not JSON arrays
--   * money is NUMERIC, dates are DATE / TIMESTAMPTZ
--   * human corrections are INSERTs into human_feedback; extracted values are never overwritten
--   * every validation run is kept; invoice_audit only points at the latest outcome

-- The `audit` schema itself is created by backend/db/01_roles_and_schemas.sh and
-- owned by agent_svc, which has no database-level CREATE privilege.

-- Every file the monitor sees, including duplicates and failures.
CREATE TABLE IF NOT EXISTS audit.file_events (
    id              BIGSERIAL    PRIMARY KEY,
    file_name       VARCHAR(255) NOT NULL,
    file_path       VARCHAR(512) NOT NULL,
    file_checksum   VARCHAR(64)  NOT NULL,
    file_size_bytes BIGINT,
    status          VARCHAR(16)  NOT NULL
        CHECK (status IN ('processing', 'processed', 'duplicate', 'failed', 'unsupported')),
    invoice_id      UUID,
    error_message   TEXT,
    detected_at     TIMESTAMPTZ  NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_file_events_checksum ON audit.file_events (file_checksum);
CREATE INDEX IF NOT EXISTS idx_file_events_detected ON audit.file_events (detected_at DESC);

CREATE TABLE IF NOT EXISTS audit.invoice_audit (
    invoice_id             UUID         PRIMARY KEY,
    file_name              VARCHAR(255) NOT NULL,
    file_path              VARCHAR(512) NOT NULL,       -- reference, not the file
    file_checksum          VARCHAR(64)  NOT NULL UNIQUE, -- detects reprocessing
    extraction_method      VARCHAR(32),                 -- pymupdf | docx | tesseract
    ocr_confidence         NUMERIC(5,2),
    raw_extracted_text     TEXT,                        -- full text, pre-translation
    source_language        VARCHAR(8),
    language_confidence    NUMERIC(4,3),
    translated_text        TEXT,
    translation_confidence NUMERIC(4,3),
    translation_status     VARCHAR(24),                 -- not_required | translated | unavailable | failed
    invoice_number         VARCHAR(64),
    vendor_name            VARCHAR(255),
    po_number              VARCHAR(64),
    invoice_date           DATE,
    currency               CHAR(3),
    subtotal_amount        NUMERIC(14,2),
    tax_rate_pct           NUMERIC(5,2),
    tax_amount             NUMERIC(14,2),
    total_amount           NUMERIC(14,2),
    extracted_raw          JSONB        NOT NULL DEFAULT '{}'::jsonb, -- variable leftovers
    validation_status      VARCHAR(16),                 -- passed | partial | failed
    recommendation         VARCHAR(16),                 -- approve | review | reject
    latest_run_number      INTEGER,
    thread_id              VARCHAR(128),                -- links to langgraph state
    indexed_at             TIMESTAMPTZ,
    processed_at           TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at             TIMESTAMPTZ  NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_invoice_audit_vendor ON audit.invoice_audit (vendor_name);
CREATE INDEX IF NOT EXISTS idx_invoice_audit_recommendation ON audit.invoice_audit (recommendation);
CREATE INDEX IF NOT EXISTS idx_invoice_audit_date ON audit.invoice_audit (invoice_date);

CREATE TABLE IF NOT EXISTS audit.invoice_line_items (
    id           BIGSERIAL     PRIMARY KEY,
    invoice_id   UUID          NOT NULL REFERENCES audit.invoice_audit(invoice_id),
    line_number  INTEGER       NOT NULL,
    item_code    VARCHAR(64),
    description  TEXT,
    quantity     NUMERIC(12,3),
    unit_price   NUMERIC(14,4),
    line_total   NUMERIC(14,2),
    UNIQUE (invoice_id, line_number)
);

-- One row per validation run (initial processing and every re-validation).
CREATE TABLE IF NOT EXISTS audit.validation_runs (
    id                BIGSERIAL    PRIMARY KEY,
    invoice_id        UUID         NOT NULL REFERENCES audit.invoice_audit(invoice_id),
    run_number        INTEGER      NOT NULL,
    trigger           VARCHAR(16)  NOT NULL CHECK (trigger IN ('initial', 'revalidation')),
    validation_status VARCHAR(16)  NOT NULL,
    recommendation    VARCHAR(16)  NOT NULL,
    missing_fields    JSONB        NOT NULL DEFAULT '[]'::jsonb,
    notes             JSONB        NOT NULL DEFAULT '[]'::jsonb,
    summary           TEXT,
    summary_source    VARCHAR(16),                       -- llm | rules
    effective_values  JSONB        NOT NULL DEFAULT '{}'::jsonb, -- values validated in this run
    report            JSONB        NOT NULL,
    report_json_path  VARCHAR(512),
    report_html_path  VARCHAR(512),
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (invoice_id, run_number)
);

CREATE TABLE IF NOT EXISTS audit.discrepancies (
    id             BIGSERIAL    PRIMARY KEY,
    invoice_id     UUID         NOT NULL REFERENCES audit.invoice_audit(invoice_id),
    run_id         BIGINT       NOT NULL REFERENCES audit.validation_runs(id),
    check_source   VARCHAR(16)  NOT NULL CHECK (check_source IN ('data', 'business')),
    rule_code      VARCHAR(48)  NOT NULL,
    field_name     VARCHAR(64)  NOT NULL,
    line_number    INTEGER,
    invoice_value  TEXT,
    erp_value      TEXT,          -- value from mock-erp, for business checks
    expected_value TEXT,          -- value computed from the invoice itself, for data checks
    deviation_pct  NUMERIC(10,4),
    severity       VARCHAR(16)  NOT NULL CHECK (severity IN ('low', 'medium', 'high')),
    message        TEXT         NOT NULL,
    detected_at    TIMESTAMPTZ  NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_discrepancies_invoice ON audit.discrepancies (invoice_id, run_id);

-- Auditor corrections and notes. Append-only: a correction is a new row,
-- the original extracted value stays untouched in invoice_audit / invoice_line_items.
CREATE TABLE IF NOT EXISTS audit.human_feedback (
    id                 BIGSERIAL    PRIMARY KEY,
    invoice_id         UUID         NOT NULL REFERENCES audit.invoice_audit(invoice_id),
    feedback_type      VARCHAR(16)  NOT NULL CHECK (feedback_type IN ('correction', 'note')),
    field_name         VARCHAR(64),
    original_value     TEXT,
    corrected_value    TEXT,
    comment            TEXT,
    corrected_by       VARCHAR(128) NOT NULL,
    corrected_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    revalidated        BOOLEAN      NOT NULL DEFAULT FALSE,
    revalidated_run_id BIGINT       REFERENCES audit.validation_runs(id)
);
CREATE INDEX IF NOT EXISTS idx_feedback_invoice ON audit.human_feedback (invoice_id, corrected_at);

-- Current view of each invoice: extracted values overlaid with the values that
-- were actually validated in the latest run (i.e. including auditor corrections).
-- Used for structured questions and the dashboard; the originals stay in invoice_audit.
CREATE OR REPLACE VIEW audit.invoice_overview AS
SELECT
    a.invoice_id,
    a.file_name,
    COALESCE(r.effective_values->>'invoice_number', a.invoice_number)            AS invoice_number,
    COALESCE(r.effective_values->>'vendor_name', a.vendor_name)                  AS vendor_name,
    COALESCE(r.effective_values->>'po_number', a.po_number)                      AS po_number,
    COALESCE((r.effective_values->>'invoice_date')::date, a.invoice_date)        AS invoice_date,
    COALESCE(r.effective_values->>'currency', a.currency)                        AS currency,
    COALESCE((r.effective_values->>'total_amount')::numeric(14,2), a.total_amount) AS total_amount,
    a.source_language,
    a.translation_status,
    a.translation_confidence,
    a.extraction_method,
    a.validation_status,
    a.recommendation,
    a.latest_run_number,
    a.indexed_at,
    a.processed_at,
    r.created_at AS last_validated_at,
    (SELECT count(*) FROM audit.discrepancies d WHERE d.run_id = r.id)          AS discrepancy_count,
    jsonb_array_length(COALESCE(r.missing_fields, '[]'::jsonb))                  AS missing_field_count,
    (SELECT count(*) FROM audit.human_feedback f WHERE f.invoice_id = a.invoice_id AND f.feedback_type = 'correction') AS correction_count
FROM audit.invoice_audit a
LEFT JOIN audit.validation_runs r
       ON r.invoice_id = a.invoice_id AND r.run_number = a.latest_run_number;
"""


class AuditRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    # ------------------------------------------------------------- lifecycle
    def apply_schema(self) -> None:
        with self._db.connection() as conn:
            conn.execute(AUDIT_SCHEMA_SQL)

    def ping(self) -> None:
        with self._db.connection() as conn:
            conn.execute("SELECT 1")

    # ------------------------------------------------------------ file events
    def invoice_id_for_checksum(self, checksum: str) -> str | None:
        with self._db.connection() as conn:
            row = conn.execute("SELECT invoice_id FROM audit.invoice_audit WHERE file_checksum = %s", (checksum,)).fetchone()
        return str(row["invoice_id"]) if row else None

    def file_event_seen(self, file_path: str, checksum: str) -> bool:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM audit.file_events WHERE file_path = %s AND file_checksum = %s LIMIT 1", (file_path, checksum)
            ).fetchone()
        return row is not None

    def record_file_event(self, *, file_name: str, file_path: str, checksum: str, size: int | None,
                          status: str, invoice_id: str | None = None, error: str | None = None) -> int:
        finished = status != "processing"
        with self._db.connection() as conn:
            row = conn.execute(
                "INSERT INTO audit.file_events (file_name, file_path, file_checksum, file_size_bytes, status, invoice_id, "
                "error_message, finished_at) VALUES (%s, %s, %s, %s, %s, %s, %s, CASE WHEN %s THEN now() END) RETURNING id",
                (file_name, file_path, checksum, size, status, invoice_id, error, finished),
            ).fetchone()
        return row["id"]

    def finish_file_event(self, event_id: int, *, status: str, invoice_id: str | None = None, error: str | None = None) -> None:
        with self._db.connection() as conn:
            conn.execute(
                "UPDATE audit.file_events SET status = %s, invoice_id = COALESCE(%s, invoice_id), error_message = %s, "
                "finished_at = now() WHERE id = %s",
                (status, invoice_id, error, event_id),
            )

    def file_event(self, event_id: int) -> dict[str, Any] | None:
        with self._db.connection() as conn:
            return conn.execute("SELECT * FROM audit.file_events WHERE id = %s", (event_id,)).fetchone()

    # --------------------------------------------------------------- invoices
    def insert_invoice(self, *, invoice_id: str, file_name: str, file_path: str, checksum: str, extraction_method: str,
                       ocr_confidence: float | None, raw_text: str, page_count: int) -> None:
        # Idempotent per invoice_id so a resumed workflow can safely repeat the extract step.
        with self._db.connection() as conn:
            conn.execute(
                "INSERT INTO audit.invoice_audit (invoice_id, file_name, file_path, file_checksum, extraction_method, "
                "ocr_confidence, raw_extracted_text, thread_id, extracted_raw) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (invoice_id) DO NOTHING",
                (invoice_id, file_name, file_path, checksum, extraction_method, ocr_confidence, raw_text,
                 f"invoice-{invoice_id}", _jsonb({"page_count": page_count})),
            )

    def save_translation(self, invoice_id: str, *, source_language: str, language_confidence: float, translation: dict) -> None:
        with self._db.connection() as conn:
            conn.execute(
                "UPDATE audit.invoice_audit SET source_language = %s, language_confidence = %s, translated_text = %s, "
                "translation_confidence = %s, translation_status = %s, updated_at = now() WHERE invoice_id = %s",
                (source_language, language_confidence, translation.get("text"), translation.get("confidence"),
                 translation.get("status"), invoice_id),
            )

    def save_parsed_fields(self, invoice_id: str, invoice: ParsedInvoice) -> None:
        """Stores the extracted values once. Later corrections go to human_feedback, never here."""
        with self._db.connection() as conn, conn.transaction():
            already = conn.execute("SELECT 1 FROM audit.invoice_line_items WHERE invoice_id = %s LIMIT 1", (invoice_id,)).fetchone()
            conn.execute(
                "UPDATE audit.invoice_audit SET invoice_number = %s, invoice_date = %s, vendor_name = %s, po_number = %s, "
                "currency = %s, subtotal_amount = %s, tax_rate_pct = %s, tax_amount = %s, total_amount = %s, "
                "extracted_raw = extracted_raw || %s, updated_at = now() WHERE invoice_id = %s",
                (invoice.invoice_number, invoice.invoice_date, invoice.vendor_name, invoice.po_number, invoice.currency,
                 invoice.subtotal_amount, invoice.tax_rate_pct, invoice.tax_amount, invoice.total_amount,
                 _jsonb(invoice.extras), invoice_id),
            )
            if already:
                return
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO audit.invoice_line_items (invoice_id, line_number, item_code, description, quantity, unit_price, line_total) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    [(invoice_id, item.line_number, item.item_code, item.description, item.quantity, item.unit_price, item.line_total)
                     for item in invoice.line_items],
                )

    def invoice_record(self, invoice_id: str) -> dict[str, Any] | None:
        with self._db.connection() as conn:
            return conn.execute("SELECT * FROM audit.invoice_audit WHERE invoice_id = %s", (invoice_id,)).fetchone()

    def extracted_invoice(self, invoice_id: str) -> ParsedInvoice:
        """Rebuilds the originally extracted values (before any correction)."""
        with self._db.connection() as conn:
            row = conn.execute("SELECT * FROM audit.invoice_audit WHERE invoice_id = %s", (invoice_id,)).fetchone()
            lines = conn.execute(
                "SELECT line_number, item_code, description, quantity, unit_price, line_total FROM audit.invoice_line_items "
                "WHERE invoice_id = %s ORDER BY line_number", (invoice_id,),
            ).fetchall()
        if row is None:
            raise KeyError(invoice_id)
        return ParsedInvoice(
            **{name: row[name] for name in ParsedInvoice.HEADER_FIELDS},
            line_items=[LineItem(**line) for line in lines],
            extras=row["extracted_raw"] or {},
        )

    def duplicate_invoice_ids(self, invoice_number: str | None, vendor_name: str | None, exclude_id: str) -> list[str]:
        if not invoice_number:
            return []
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT invoice_id FROM audit.invoice_audit WHERE upper(invoice_number) = upper(%s) "
                "AND coalesce(lower(vendor_name), '') = coalesce(lower(%s), '') AND invoice_id <> %s AND processed_at < "
                "(SELECT processed_at FROM audit.invoice_audit WHERE invoice_id = %s)",
                (invoice_number, vendor_name, exclude_id, exclude_id),
            ).fetchall()
        return [str(row["invoice_id"]) for row in rows]

    # -------------------------------------------------------------- feedback
    def corrections(self, invoice_id: str) -> list[dict[str, Any]]:
        with self._db.connection() as conn:
            return conn.execute(
                "SELECT id, field_name, original_value, corrected_value, corrected_by, corrected_at, revalidated "
                "FROM audit.human_feedback WHERE invoice_id = %s AND feedback_type = 'correction' ORDER BY corrected_at, id",
                (invoice_id,),
            ).fetchall()

    def insert_feedback(self, invoice_id: str, *, feedback_type: str, corrected_by: str, field_name: str | None = None,
                        original_value: str | None = None, corrected_value: str | None = None, comment: str | None = None) -> int:
        with self._db.connection() as conn:
            row = conn.execute(
                "INSERT INTO audit.human_feedback (invoice_id, feedback_type, field_name, original_value, corrected_value, "
                "comment, corrected_by) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (invoice_id, feedback_type, field_name, original_value, corrected_value, comment, corrected_by),
            ).fetchone()
        return row["id"]

    # ------------------------------------------------------------ validation
    def next_run_number(self, invoice_id: str) -> int:
        with self._db.connection() as conn:
            row = conn.execute("SELECT coalesce(max(run_number), 0) + 1 AS n FROM audit.validation_runs WHERE invoice_id = %s", (invoice_id,)).fetchone()
        return row["n"]

    def save_run(self, invoice_id: str, *, run_number: int, trigger: str, report: dict[str, Any], findings: list[Finding],
                 effective_values: dict[str, Any], json_path: str | None, html_path: str | None) -> int:
        with self._db.connection() as conn, conn.transaction():
            run_id = conn.execute(
                "INSERT INTO audit.validation_runs (invoice_id, run_number, trigger, validation_status, recommendation, "
                "missing_fields, notes, summary, summary_source, effective_values, report, report_json_path, report_html_path) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (invoice_id, run_number, trigger, report["validation_status"], report["recommendation"],
                 _jsonb(report["missing_fields"]), _jsonb(report["notes"]), report["summary"], report["summary_source"],
                 _jsonb(effective_values), _jsonb(report), json_path, html_path),
            ).fetchone()["id"]
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO audit.discrepancies (invoice_id, run_id, check_source, rule_code, field_name, line_number, "
                    "invoice_value, erp_value, expected_value, deviation_pct, severity, message) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [(invoice_id, run_id, f.check_source.value, f.rule_code, f.field_name, f.line_number, f.invoice_value,
                      f.erp_value, f.expected_value, f.deviation_pct, f.severity.value, f.message) for f in findings],
                )
            conn.execute(
                "UPDATE audit.invoice_audit SET validation_status = %s, recommendation = %s, latest_run_number = %s, "
                "updated_at = now() WHERE invoice_id = %s",
                (report["validation_status"], report["recommendation"], run_number, invoice_id),
            )
            if trigger == "revalidation":
                conn.execute(
                    "UPDATE audit.human_feedback SET revalidated = TRUE, revalidated_run_id = %s "
                    "WHERE invoice_id = %s AND feedback_type = 'correction' AND revalidated = FALSE",
                    (run_id, invoice_id),
                )
        return run_id

    def latest_report(self, invoice_id: str) -> dict[str, Any] | None:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT report, report_html_path, report_json_path FROM audit.validation_runs WHERE invoice_id = %s "
                "ORDER BY run_number DESC LIMIT 1", (invoice_id,),
            ).fetchone()
        return row

    # --------------------------------------------------------------- indexing
    def mark_indexed(self, invoice_id: str) -> None:
        with self._db.connection() as conn:
            conn.execute("UPDATE audit.invoice_audit SET indexed_at = now() WHERE invoice_id = %s", (invoice_id,))

    def invoices_to_index(self, *, only_unindexed: bool) -> list[str]:
        sql = "SELECT invoice_id FROM audit.invoice_audit WHERE latest_run_number IS NOT NULL"
        if only_unindexed:
            sql += " AND indexed_at IS NULL"
        with self._db.connection() as conn:
            return [str(row["invoice_id"]) for row in conn.execute(sql + " ORDER BY processed_at").fetchall()]

    def indexing_source(self, invoice_id: str) -> dict[str, Any] | None:
        """Everything the RAG index is built from, read from PostgreSQL (never from the original file)."""
        with self._db.connection() as conn:
            invoice = conn.execute(
                "SELECT invoice_id, invoice_number, vendor_name, po_number, source_language, raw_extracted_text, translated_text "
                "FROM audit.invoice_audit WHERE invoice_id = %s", (invoice_id,),
            ).fetchone()
            run = conn.execute(
                "SELECT run_number, report FROM audit.validation_runs WHERE invoice_id = %s ORDER BY run_number DESC LIMIT 1",
                (invoice_id,),
            ).fetchone()
        if invoice is None:
            return None
        return {**invoice, "invoice_id": str(invoice["invoice_id"]), "run": run}

    # ------------------------------------------------------- structured query
    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._db.connection() as conn:
            return conn.execute(sql, params).fetchall()

    def counts(self) -> dict[str, int]:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT count(*) AS invoices, count(*) FILTER (WHERE indexed_at IS NOT NULL) AS indexed FROM audit.invoice_audit"
            ).fetchone()
        return {key: int(value) for key, value in row.items()}


# ============================================================================
# LangGraph checkpoint saver backed by PostgreSQL (schema `langgraph`).
#
# The provided requirements include LangGraph but not its PostgreSQL saver
# package, so this module implements the saver interface directly. Its storage
# layout follows the official saver: checkpoints, checkpoint_blobs (one row per
# channel value version) and checkpoint_writes (pending writes of each task).
# Values are serialised with LangGraph's own serializer, so the stored state is
# the same binary format LangGraph uses everywhere.
# ============================================================================

CHECKPOINT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id            TEXT  NOT NULL,
    checkpoint_ns        TEXT  NOT NULL DEFAULT '',
    checkpoint_id        TEXT  NOT NULL,
    parent_checkpoint_id TEXT,
    checkpoint_type      TEXT  NOT NULL,
    checkpoint           BYTEA NOT NULL,
    metadata_type        TEXT  NOT NULL,
    metadata             BYTEA NOT NULL,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id     TEXT  NOT NULL,
    checkpoint_ns TEXT  NOT NULL DEFAULT '',
    channel       TEXT  NOT NULL,
    version       TEXT  NOT NULL,
    value_type    TEXT  NOT NULL,
    blob          BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);
CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id     TEXT    NOT NULL,
    checkpoint_ns TEXT    NOT NULL DEFAULT '',
    checkpoint_id TEXT    NOT NULL,
    task_id       TEXT    NOT NULL,
    idx           INTEGER NOT NULL,
    channel       TEXT    NOT NULL,
    value_type    TEXT    NOT NULL,
    blob          BYTEA,
    task_path     TEXT    NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
"""


class PostgresCheckpointSaver(BaseCheckpointSaver[str]):
    def __init__(self, database: Database) -> None:
        super().__init__()
        self._db = database  # search_path must point at the `langgraph` schema

    def setup(self) -> None:
        with self._db.connection() as conn:
            conn.execute(CHECKPOINT_SCHEMA_SQL)

    # ------------------------------------------------------------------ write
    def put(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata,
            new_versions: ChannelVersions) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        namespace = config["configurable"].get("checkpoint_ns", "")
        stored = checkpoint.copy()
        values: dict[str, Any] = stored.pop("channel_values")  # type: ignore[misc]
        checkpoint_type, checkpoint_bytes = self.serde.dumps_typed(stored)
        metadata_type, metadata_bytes = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        with self._db.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, value_type, blob) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                [(thread_id, namespace, channel, str(version), *(self.serde.dumps_typed(values[channel]) if channel in values else ("empty", None)))
                 for channel, version in new_versions.items()],
            )
            cur.execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint_type, "
                "checkpoint, metadata_type, metadata) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET checkpoint_type = EXCLUDED.checkpoint_type, "
                "checkpoint = EXCLUDED.checkpoint, metadata_type = EXCLUDED.metadata_type, metadata = EXCLUDED.metadata",
                (thread_id, namespace, checkpoint["id"], config["configurable"].get("checkpoint_id"),
                 checkpoint_type, checkpoint_bytes, metadata_type, metadata_bytes),
            )
        return {"configurable": {"thread_id": thread_id, "checkpoint_ns": namespace, "checkpoint_id": checkpoint["id"]}}

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = "") -> None:
        thread_id = config["configurable"]["thread_id"]
        namespace = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        rows = []
        for position, (channel, value) in enumerate(writes):
            idx = WRITES_IDX_MAP.get(channel, position)
            rows.append((idx >= 0, (thread_id, namespace, checkpoint_id, task_id, idx, channel, *self.serde.dumps_typed(value), task_path)))
        insert = ("INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, value_type, blob, task_path) "
                  "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx) ")
        with self._db.connection() as conn, conn.cursor() as cur:
            # Regular writes keep the first value; special writes (errors, interrupts) are replaced.
            if keep := [row for regular, row in rows if regular]:
                cur.executemany(insert + "DO NOTHING", keep)
            if replace := [row for regular, row in rows if not regular]:
                cur.executemany(insert + "DO UPDATE SET channel = EXCLUDED.channel, value_type = EXCLUDED.value_type, "
                                "blob = EXCLUDED.blob, task_path = EXCLUDED.task_path", replace)

    def delete_thread(self, thread_id: str) -> None:
        with self._db.connection() as conn:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                conn.execute(f"DELETE FROM {table} WHERE thread_id = %s", (thread_id,))

    # ------------------------------------------------------------------- read
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        found = self._select(config, limit=1)
        return found[0] if found else None

    def list(self, config: RunnableConfig | None, *, filter: dict[str, Any] | None = None,
             before: RunnableConfig | None = None, limit: int | None = None) -> Iterator[CheckpointTuple]:
        yielded = 0
        for item in self._select(config, before=before):
            if filter and not all(item.metadata.get(key) == value for key, value in filter.items()):
                continue
            yield item
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def _select(self, config: RunnableConfig | None, *, before: RunnableConfig | None = None,
                limit: int | None = None) -> list[CheckpointTuple]:
        conditions, params = [], []
        if config:
            conditions.append("thread_id = %s")
            params.append(config["configurable"]["thread_id"])
            if (namespace := config["configurable"].get("checkpoint_ns")) is not None:
                conditions.append("checkpoint_ns = %s")
                params.append(namespace)
            if checkpoint_id := get_checkpoint_id(config):
                conditions.append("checkpoint_id = %s")
                params.append(checkpoint_id)
        if before and (before_id := get_checkpoint_id(before)):
            conditions.append("checkpoint_id < %s")
            params.append(before_id)
        sql = "SELECT * FROM checkpoints" + (" WHERE " + " AND ".join(conditions) if conditions else "")
        sql += " ORDER BY checkpoint_id DESC" + (f" LIMIT {int(limit)}" if limit else "")

        # Built eagerly so the pooled connection is returned before the caller iterates.
        with self._db.connection() as conn:
            return [self._tuple(conn, row) for row in conn.execute(sql, params).fetchall()]

    def _tuple(self, conn, row: dict[str, Any]) -> CheckpointTuple:
        key = (row["thread_id"], row["checkpoint_ns"])
        checkpoint: Checkpoint = self.serde.loads_typed((row["checkpoint_type"], bytes(row["checkpoint"])))
        channel_values = {}
        for channel, version in checkpoint["channel_versions"].items():
            blob = conn.execute(
                "SELECT value_type, blob FROM checkpoint_blobs WHERE thread_id = %s AND checkpoint_ns = %s AND channel = %s AND version = %s",
                (*key, channel, str(version)),
            ).fetchone()
            if blob and blob["value_type"] != "empty":
                channel_values[channel] = self.serde.loads_typed((blob["value_type"], bytes(blob["blob"])))
        writes = conn.execute(
            "SELECT task_id, channel, value_type, blob FROM checkpoint_writes WHERE thread_id = %s AND checkpoint_ns = %s "
            "AND checkpoint_id = %s ORDER BY task_id, idx", (*key, row["checkpoint_id"]),
        ).fetchall()
        configurable = {"thread_id": row["thread_id"], "checkpoint_ns": row["checkpoint_ns"]}
        return CheckpointTuple(
            config={"configurable": {**configurable, "checkpoint_id": row["checkpoint_id"]}},
            checkpoint={**checkpoint, "channel_values": channel_values},
            metadata=self.serde.loads_typed((row["metadata_type"], bytes(row["metadata"]))),
            pending_writes=[(w["task_id"], w["channel"], self.serde.loads_typed((w["value_type"], bytes(w["blob"]))))
                            for w in writes],
            parent_config={"configurable": {**configurable, "checkpoint_id": row["parent_checkpoint_id"]}}
            if row["parent_checkpoint_id"] else None,
        )

    # --------------------------------------------------------------- versions
    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_version = 0
        elif isinstance(current, int):
            current_version = current
        else:
            current_version = int(current.split(".")[0])
        return f"{current_version + 1:032}.{random.random():016}"
