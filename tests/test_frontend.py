"""Dashboard tests: renders frontend/app.py and each page headlessly with Streamlit's AppTest.

The database and the agent are replaced with in-memory fakes, so these tests
check page logic and wiring (what is shown, what is sent to the agent), not
the services themselves.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
sys.path.insert(0, str(FRONTEND))

import app as dashboard  # noqa: E402  (frontend/app.py; importing it does not start the app)

INVOICE_ID = "3bb086b1-3796-49d8-bacc-c4f5cabafce4"
NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

REPORT = {
    "invoice": {
        "invoice_number": "INV-1001", "vendor_name": "Global Logistics Ltd", "po_number": "PO-1001", "invoice_date": "2025-03-14",
        "currency": "USD", "total_amount": "1617.00",
        "line_items": [{"line_number": 2, "item_code": "SKU-002", "description": "Industrial Gloves", "quantity": "120",
                        "unit_price": "3.50", "line_total": "420.00"}],
    },
    "language": {"source_language": "en", "translation_status": "not_required", "translation_confidence": 1.0},
    "erp": {"purchase_order": {"po_number": "PO-1001", "vendor_id": "VEND-001", "currency": "USD",
                               "line_items": [{"line_number": 2, "item_code": "SKU-002", "description": "Industrial Gloves",
                                               "quantity": "120", "unit_price": "3.00"}]},
            "vendor": {"vendor_name": "Global Logistics Ltd"}},
    "recommendation": "review",
}
DISCREPANCY = {"check_source": "business", "rule_code": "unit_price_mismatch", "field_name": "unit_price", "line_number": 2,
               "invoice_value": "3.5", "erp_value": "3", "expected_value": None, "deviation_pct": Decimal("16.6667"),
               "severity": "medium", "message": "Line 2 (SKU-002): unit price 3.5 deviates 16.67% from PO price 3."}


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    calls: dict[str, list] = {"corrections": [], "questions": []}
    monkeypatch.setattr(dashboard, "db_check_database", lambda: None)
    monkeypatch.setattr(dashboard, "db_invoices", lambda: pd.DataFrame([{
        "invoice_id": INVOICE_ID, "invoice_number": "INV-1001", "vendor_name": "Global Logistics Ltd", "invoice_date": date(2025, 3, 14),
        "total_amount": Decimal("1617.00"), "currency": "USD", "recommendation": "review", "validation_status": "partial",
        "discrepancy_count": 1, "missing_field_count": 0, "correction_count": 0, "source_language": "en",
        "file_name": "INV_EN_001.pdf", "last_validated_at": NOW,
    }]))
    monkeypatch.setattr(dashboard, "db_invoice", lambda _id: {
        "extraction_method": "pymupdf", "ocr_confidence": None, "raw_extracted_text": "Invoice No: INV-1001",
        "translated_text": None, "source_language": "en", "file_name": "INV_EN_001.pdf"})
    monkeypatch.setattr(dashboard, "db_runs", lambda _id: [{
        "id": 7, "run_number": 1, "trigger": "initial", "recommendation": "review", "validation_status": "partial",
        "summary": "Unit price above the PO.", "summary_source": "rules", "missing_fields": [], "notes": [], "report": REPORT,
        "created_at": NOW}])
    monkeypatch.setattr(dashboard, "db_discrepancies", lambda _run: [DISCREPANCY])
    monkeypatch.setattr(dashboard, "db_feedback", lambda _id: [])
    monkeypatch.setattr(dashboard, "db_file_events", lambda: pd.DataFrame([{
        "id": 1, "file_name": "INV_EN_001.pdf", "status": "processed", "error_message": None, "detected_at": NOW,
        "finished_at": NOW, "invoice_id": INVOICE_ID}]))
    monkeypatch.setattr(dashboard, "api_health", lambda: {"dependencies": {"postgres": "ok"}, "models": {"rag": "not configured"}})
    monkeypatch.setattr(dashboard, "api_report_html", lambda _id: "<html></html>")

    def submit_correction(invoice_id, corrected_by, field_name, value, comment):
        calls["corrections"].append((invoice_id, corrected_by, field_name, value, comment))
        return {"revalidation": {"run_number": 2, "recommendation": "approve"}}

    def ask(question, invoice_id):
        calls["questions"].append((question, invoice_id))
        return {"answer": "There is 1 rejected invoice.", "route": "sql", "accepted": True, "cached": False, "sources": []}

    monkeypatch.setattr(dashboard, "api_submit_correction", submit_correction)
    monkeypatch.setattr(dashboard, "api_ask", ask)
    return calls


def run_app() -> AppTest:
    """Runs the dashboard's main(), as `streamlit run app.py` does: page set-up, navigation, default page."""

    def script() -> None:
        import app as dashboard

        dashboard.main()

    app = AppTest.from_function(script, default_timeout=30)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def run_page(page_function: str) -> AppTest:
    """Runs a single page function with the dashboard's styling, using the faked services."""

    def script(page_function: str) -> None:
        import app as dashboard

        dashboard.apply_style()
        getattr(dashboard, page_function)()

    app = AppTest.from_function(script, args=(page_function,), default_timeout=30)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def all_markdown(app: AppTest) -> str:
    return "\n".join(m.value for m in app.markdown)


def test_app_opens_on_the_review_queue_with_navigation():
    app = run_app()
    assert app.title[0].value == "Review queue"
    assert "Manual review" in all_markdown(app)
    assert any("Language models not configured" in i.value for i in app.sidebar.info)


def test_invoice_page_shows_decision_and_highlights_the_deviating_price():
    app = run_page("invoice_page")
    text = all_markdown(app)
    assert "INV-1001" in text and "Manual review" in text and "deviates 16.67%" in text
    assert "<td class='num off'>3.50</td>" in text  # price highlighted against the PO's 3.00


def test_correction_form_sends_the_correction_to_the_agent(fakes):
    app = run_page("invoice_page")
    form_inputs = [t for t in app.text_input if t.label in ("Your name", "Correct value")]
    form_inputs[0].set_value("ann")
    field = next(s for s in app.selectbox if s.label == "Field to correct")
    field.set_value("line_items[2].unit_price")
    form_inputs[1].set_value("3.00")
    next(b for b in app.button if b.label == "Save correction and re-validate").click()
    app.run()
    assert fakes["corrections"] == [(INVOICE_ID, "ann", "line_items[2].unit_price", "3.00", "")]


def test_correction_requires_name_and_value(fakes):
    app = run_page("invoice_page")
    next(b for b in app.button if b.label == "Save correction and re-validate").click()
    app.run()
    assert fakes["corrections"] == []
    assert any("Enter your name" in e.value for e in app.error)


def test_ask_page_sends_question_with_scope(fakes):
    app = run_page("ask_page")
    app.chat_input[0].set_value("How many invoices were rejected?").run()
    assert fakes["questions"] == [("How many invoices were rejected?", None)]
    assert "There is 1 rejected invoice." in all_markdown(app)


def test_intake_page_lists_detected_files():
    app = run_page("intake_page")
    assert app.title[0].value == "Intake"
    assert app.dataframe[0].value.iloc[0]["status"] == "Audited"
