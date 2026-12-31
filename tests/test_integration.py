"""End-to-end test against a running stack (docker compose up, or services run natively).

    pip install -r requirements.txt -c constraints.txt
    pytest tests/test_integration.py -v

Uses the published ports: agent on localhost:8000 and PostgreSQL on localhost:5432,
reading the audit trail as the read-only dashboard role (UI_DB_* from .env).
Each run creates a new invoice with a unique number, so it can be repeated safely.
"""

from __future__ import annotations

import io
import os
import time
import uuid
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import httpx
import psycopg
import pytest
from psycopg.rows import dict_row

REPO = Path(__file__).resolve().parents[1]
AGENT = os.getenv("AGENT_URL", "http://localhost:8000")


def _env_file() -> dict[str, str]:
    values = {}
    env_path = REPO / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


ENV = {**_env_file(), **os.environ}


@pytest.fixture(scope="module")
def db():
    conn = psycopg.connect(
        host=ENV.get("TEST_DB_HOST", "localhost"), port=ENV.get("TEST_DB_PORT", "5432"), dbname=ENV.get("POSTGRES_DB", "invoice_auditor"),
        user=ENV.get("UI_DB_USER", "ui_svc"), password=ENV["UI_DB_PASSWORD"], row_factory=dict_row, autocommit=True,
    )
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def agent():
    with httpx.Client(base_url=AGENT, timeout=180) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        yield client


# Minimal DOCX files built with the standard library (python-docx is not in requirements.txt).
_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
)
_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
    'Target="word/document.xml"/></Relationships>'
)


def _paragraph(text: str) -> str:
    return f'<w:p><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


def build_docx(paragraphs_before: list[str], table: list[list[str]], paragraphs_after: list[str]) -> bytes:
    rows = "".join("<w:tr>" + "".join(f"<w:tc>{_paragraph(cell)}</w:tc>" for cell in row) + "</w:tr>" for row in table)
    body = "".join(map(_paragraph, paragraphs_before)) + f"<w:tbl>{rows}</w:tbl>" + "".join(map(_paragraph, paragraphs_after))
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
        archive.writestr("_rels/.rels", _RELS)
        archive.writestr("word/document.xml", document)
    return buffer.getvalue()


def _invoice_docx(invoice_number: str, glove_price: str, symbol: str = "$") -> bytes:
    gloves_total = 120 * float(glove_price)
    subtotal = 600 + gloves_total
    return build_docx(
        ["Global Logistics Ltd", "12 Harbor Street, London, UK", f"Invoice No: {invoice_number}",
         "Invoice Date: 14 March 2025", "PO Reference: PO-1001"],
        [["Item Code", "Description", "Qty", "Unit", "Total"],
         ["SKU-001", "Pallet Wrapping Film", "50", "12.00", "600.00"],
         ["SKU-002", "Industrial Gloves", "120", glove_price, f"{gloves_total:.2f}"]],
        [f"Subtotal: {symbol}{subtotal:.2f}", f"Tax (10%): {symbol}{subtotal * 0.1:.2f}", f"Total: {symbol}{subtotal * 1.1:.2f}"],
    )


def _wait_for(db, sql: str, params: tuple, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = db.execute(sql, params).fetchone()
        if row:
            return row
        time.sleep(2)
    pytest.fail(f"Timed out waiting for: {sql} {params}")


def _upload_and_wait(agent, db, number: str, content: bytes) -> dict:
    response = agent.post("/invoices/upload", files={"file": (f"{number}.docx", content)})
    assert response.status_code == 201, response.text
    return _wait_for(db, "SELECT * FROM audit.invoice_overview WHERE invoice_number = %s AND latest_run_number IS NOT NULL", (number,))


def test_price_above_po_tolerance_goes_to_review(agent, db):
    number = f"INV-IT-{uuid.uuid4().hex[:8].upper()}"
    invoice = _upload_and_wait(agent, db, number, _invoice_docx(number, glove_price="3.50"))
    assert invoice["recommendation"] == "review"
    # Low-severity notes (e.g. rules.yml stale_invoice_days) do not block approval; check the blocking finding.
    [discrepancy] = db.execute("SELECT * FROM audit.discrepancies WHERE invoice_id = %s AND severity <> 'low'",
                               (invoice["invoice_id"],)).fetchall()
    assert (discrepancy["rule_code"], discrepancy["invoice_value"], discrepancy["erp_value"]) == ("unit_price_mismatch", "3.5", "3")
    assert float(discrepancy["deviation_pct"]) == pytest.approx(16.6667)


def test_invoice_lifecycle(agent, db):
    number = f"INV-IT-{uuid.uuid4().hex[:8].upper()}"
    content = _invoice_docx(number, glove_price="3.00", symbol="")  # no currency anywhere on the document

    # 1. Intake through the API lands the file in the monitored folder; the monitor audits it.
    invoice = _upload_and_wait(agent, db, number, content)
    record = db.execute("SELECT * FROM audit.invoice_audit WHERE invoice_id = %s", (invoice["invoice_id"],)).fetchone()
    assert record["extraction_method"] == "docx" and number in record["raw_extracted_text"] and len(record["file_checksum"]) == 64
    assert db.execute("SELECT count(*) AS n FROM audit.invoice_line_items WHERE invoice_id = %s", (invoice["invoice_id"],)).fetchone()["n"] == 2
    run = db.execute("SELECT * FROM audit.validation_runs WHERE invoice_id = %s", (invoice["invoice_id"],)).fetchone()
    assert invoice["recommendation"] == "review" and run["missing_fields"] == ["currency"]

    # 2. The auditor supplies the missing value; re-validation approves; the extraction is untouched.
    response = agent.post(f"/invoices/{invoice['invoice_id']}/corrections", json={
        "corrected_by": "integration-test", "comment": "Currency confirmed with the vendor",
        "corrections": [{"field_name": "currency", "corrected_value": "usd"}],
    })
    assert response.status_code == 201, response.text
    assert response.json()["revalidation"]["recommendation"] == "approve"
    assert db.execute("SELECT currency FROM audit.invoice_audit WHERE invoice_id = %s", (invoice["invoice_id"],)).fetchone()["currency"] is None
    runs = db.execute("SELECT trigger, recommendation FROM audit.validation_runs WHERE invoice_id = %s ORDER BY run_number", (invoice["invoice_id"],)).fetchall()
    assert [(r["trigger"], r["recommendation"]) for r in runs] == [("initial", "review"), ("revalidation", "approve")]
    feedback = db.execute("SELECT * FROM audit.human_feedback WHERE invoice_id = %s", (invoice["invoice_id"],)).fetchone()
    assert feedback["revalidated"] and feedback["original_value"] is None and feedback["corrected_value"] == "USD"
    assert db.execute("SELECT currency FROM audit.invoice_overview WHERE invoice_id = %s", (invoice["invoice_id"],)).fetchone()["currency"] == "USD"

    # 3. The same bytes under another name are recognised as a duplicate by checksum.
    agent.post("/invoices/upload", files={"file": (f"renamed-{number}.docx", content)})
    event = _wait_for(db, "SELECT * FROM audit.file_events WHERE file_name = %s AND status <> 'processing'", (f"renamed-{number}.docx",))
    assert event["status"] == "duplicate" and str(event["invoice_id"]) == str(invoice["invoice_id"])

    # 4. Reports are downloadable from the agent.
    assert number in agent.get(f"/invoices/{invoice['invoice_id']}/report.html").text
    assert agent.get(f"/invoices/{invoice['invoice_id']}/report.json").json()["recommendation"] == "approve"


def test_structured_question_is_answered_from_sql(agent):
    response = agent.post("/query", json={"question": "How many invoices were approved?"})
    assert response.status_code == 200, response.text
    assert response.json()["route"] == "sql"


def test_rejects_unsupported_upload(agent):
    assert agent.post("/invoices/upload", files={"file": ("notes.txt", b"hello")}).status_code == 415


def test_dashboard_role_cannot_write_or_read_erp(db):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db.execute("SELECT * FROM erp.purchase_orders")
    with pytest.raises(psycopg.Error):
        db.execute("DELETE FROM audit.human_feedback")
