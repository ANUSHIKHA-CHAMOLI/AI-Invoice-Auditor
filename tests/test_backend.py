"""Backend unit tests: parsing, validation, decisions, corrections, RAG and the checkpointer.

    pytest tests/test_backend.py

No service is needed, except for the checkpointer test, which runs when
CHECKPOINT_TEST_DB_PASSWORD (the agent_svc password) is set.
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from sqlalchemy.engine import URL

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_SAMPLES = REPO_ROOT / "data" / "sample_invoices"
EXTRA_SAMPLES = REPO_ROOT / "tests" / "samples"

sys.path.insert(0, str(REPO_ROOT / "backend"))
os.environ.setdefault("AGENT_DB_NAME", "test")
os.environ.setdefault("AGENT_DB_USER", "test")
os.environ.setdefault("AGENT_DB_PASSWORD", "test")
os.environ.setdefault("CONFIG_DIR", str(REPO_ROOT / "config"))
os.environ.setdefault("PROMPTS_DIR", str(REPO_ROOT / "backend" / "prompts"))

from database import (  # noqa: E402  (backend modules are importable once the path is set)
    Database,
    LineItem,
    ParsedInvoice,
    PostgresCheckpointSaver,
    Recommendation,
    Severity,
    ValidationStatus,
)
from extraction import InvoiceParser, extract_text, parse_date, parse_number  # noqa: E402
from llm import ModelCallError, cache_key, parse_json_object  # noqa: E402
from rag import RagPipeline, chunk_text, report_text, rerank, try_structured_answer  # noqa: E402
from validation import (  # noqa: E402
    ErpUnavailableError,
    InvalidCorrectionError,
    apply_corrections,
    current_value,
    normalise_correction,
    normalise_name,
    validate_against_erp,
    validate_invoice_data,
)
from workflow import decide, render_html  # noqa: E402

requires_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")


@pytest.fixture(scope="session")
def rules():
    from settings import get_rules

    return get_rules()


# ============================================================================
# Parsing
# ============================================================================


@pytest.mark.parametrize("text, language, expected", [
    ("1,617.00", None, "1617.00"),
    ("1.617,00", "de", "1617.00"),
    ("25.00€", None, "25.00"),
    ("$1.25", None, "1.25"),
    ("40000", None, "40000"),
    ("134,462,512.00", None, "134462512.00"),
    ("1.000", "de", "1000"),
    ("1.000", None, "1.000"),
    ("0,30 €", "es", "0.30"),
    ("no number", None, None),
])
def test_parse_number(text, language, expected):
    assert parse_number(text, language=language) == (None if expected is None else Decimal(expected))


@pytest.mark.parametrize("text, expected", [
    ("14 March 2025", date(2025, 3, 14)),
    ("02.05.2025", date(2025, 5, 2)),
    ("10 de abril de 2025", date(2025, 4, 10)),
    ("25-May-2025", date(2025, 5, 25)),
    ("March 14, 2025", date(2025, 3, 14)),
    ("2025-06-01", date(2025, 6, 1)),
    ("05/13/2025", date(2025, 5, 13)),  # month-first only when day-first is impossible
    ("3. März 2025", date(2025, 3, 3)),
    ("31.02.2025", None),
])
def test_parse_date(text, expected):
    assert parse_date(text) == expected


@pytest.fixture
def parser(rules):
    return InvoiceParser(rules.currency_symbols, rules.dates.accepted_formats)


def test_pipe_table_with_codes(parser):
    text = (
        "Global Logistics Ltd\nInvoice No: INV-1001\nInvoice Date: 14 March 2025\nPO Reference: PO-1001\n"
        "Item Code | Description | Qty | Unit | Total\n"
        "SKU-001 | Pallet Wrapping Film | 50 | 12.00| 600.00\n"
        "SKU-002 | Industrial Gloves |120 | 3.50 | 420.00\n"
        "Subtotal: $1020.00\nTax (10%): $102.00\nTotal: $1122.00\n"
    )
    invoice = parser.parse(text)
    assert (invoice.invoice_number, invoice.po_number, invoice.vendor_name) == ("INV-1001", "PO-1001", "Global Logistics Ltd")
    assert invoice.invoice_date == date(2025, 3, 14)
    assert (invoice.currency, invoice.subtotal_amount, invoice.tax_rate_pct, invoice.tax_amount, invoice.total_amount) == \
        ("USD", Decimal("1020.00"), Decimal("10"), Decimal("102.00"), Decimal("1122.00"))
    assert [(i.item_code, i.quantity, i.unit_price) for i in invoice.line_items] == [
        ("SKU-001", Decimal("50"), Decimal("12.00")), ("SKU-002", Decimal("120"), Decimal("3.50")),
    ]


def test_subtotal_is_not_mistaken_for_total(parser):
    invoice = parser.parse("Vendor\nSubtotal: 100.00\nTax: 10.00\nTotal: 110.00\n")
    assert (invoice.subtotal_amount, invoice.tax_amount, invoice.total_amount) == (Decimal("100.00"), Decimal("10.00"), Decimal("110.00"))


def test_whitespace_rows_require_consistent_arithmetic(parser):
    text = "Vendor\nItem Qty Unit Total\nFuel Surcharge 1 120 120\nVoyage 1TUB2 Vessel 5 3 99\nSubtotal 120\n"
    items = parser.parse(text).line_items
    assert [(i.description, i.unit_price) for i in items] == [("Fuel Surcharge", Decimal("120"))]


def test_labelled_single_item(parser):
    text = "BlueOcean\nInvoice No: INV-1002\nDescription: Container Seals\nQuantity: 200 units\nUnit Price: $1.25\nTotal Amount Due: $275.00\n"
    invoice = parser.parse(text)
    assert invoice.total_amount == Decimal("275.00")
    assert [(i.description, i.quantity, i.unit_price, i.line_total) for i in invoice.line_items] == [
        ("Container Seals", Decimal("200"), Decimal("1.25"), None)]


def test_ambiguous_currency_is_left_empty(parser):
    invoice = parser.parse("Vendor\nTotal: 10 USD and 10 EUR\n")
    assert invoice.currency is None
    assert invoice.extras["field_sources"]["currency"].startswith("ambiguous")


def test_missing_fields_stay_empty(parser):
    invoice = parser.parse("OceanFreight Pvt Ltd\nDate: 1 June 2025\nPO: PO-1006\nTotal: 44000\n")
    assert invoice.invoice_number is None
    assert invoice.po_number == "PO-1006"


# Expected values come from reading the sample documents by eye.
SAMPLE_EXPECTATIONS = {
    DATA_SAMPLES / "pdf" / "INV_EN_001.pdf": ("INV-1001", "PO-1001", "USD", "1617.00", 3),
    DATA_SAMPLES / "pdf" / "INV_EN_002.pdf": ("INV-1002", "PO-1002", "USD", "275.00", 1),
    DATA_SAMPLES / "pdf" / "INV_DE_004.pdf": ("RE-2025-004", "PO-1004", "EUR", "1760.00", 2),
    DATA_SAMPLES / "pdf" / "INV_EN_006_malformed.pdf": (None, "PO-1006", None, "44000", 1),
    DATA_SAMPLES / "pdf" / "Actual_invoice.pdf": ("C24TAA0XXX3406", None, "VND", "134462512.00", 0),
    EXTRA_SAMPLES / "INV_ES_003.pdf": ("FAC-2025-003", "PO-1003", "EUR", "374.00", 2),
    EXTRA_SAMPLES / "INV_DE_004.docx": ("RE-2025-004", "PO-1004", "EUR", "1760.00", 2),
}


@pytest.mark.parametrize("path", sorted(SAMPLE_EXPECTATIONS), ids=lambda path: path.name)
def test_sample_documents(parser, path):
    from workflow import detect_language

    extracted = extract_text(path, "eng")
    invoice = parser.parse(extracted.text, language=detect_language(extracted.text).code)
    number, po, currency, total, lines = SAMPLE_EXPECTATIONS[path]
    assert (invoice.invoice_number, invoice.po_number, invoice.currency) == (number, po, currency)
    assert invoice.total_amount == Decimal(total)
    assert len(invoice.line_items) == lines


def test_dates_use_formats_from_rules(rules):
    assert parse_date("25-May-2025", tuple(rules.dates.accepted_formats)) == date(2025, 5, 25)
    assert parse_date("2025-06-01", tuple(rules.dates.accepted_formats)) == date(2025, 6, 1)


@requires_tesseract
def test_scanned_png_uses_ocr(parser):
    extracted = extract_text(DATA_SAMPLES / "images" / "INV_EN_005_scan.png", "eng")
    assert extracted.method == "tesseract" and extracted.ocr_confidence is not None
    invoice = parser.parse(extracted.text)
    assert invoice.po_number == "PO-1005"
    assert invoice.total_amount == Decimal("255.75")
    assert [i.description for i in invoice.line_items] == ["Fuel Surcharge", "Express Boxes"]


@requires_tesseract
def test_pdf_without_text_layer_falls_back_to_ocr(tmp_path):
    from PIL import Image

    image_only_pdf = tmp_path / "scan.pdf"
    with Image.open(DATA_SAMPLES / "images" / "INV_EN_005_scan.png") as image:
        image.convert("RGB").save(image_only_pdf, "PDF", resolution=150)
    extracted = extract_text(image_only_pdf, "eng")
    assert extracted.method == "tesseract"
    assert "PO-1005" in extracted.text


# ============================================================================
# Validation
# ============================================================================


TODAY = date(2026, 1, 15)
NO_TRANSLATION = {"status": "not_required", "confidence": 1.0}


def invoice(**overrides) -> ParsedInvoice:
    values = dict(
        invoice_number="INV-1", invoice_date=date(2026, 1, 10), vendor_name="Global Logistics Ltd", po_number="PO-1001",
        currency="USD", subtotal_amount=Decimal("1020.00"), tax_rate_pct=Decimal("10"), tax_amount=Decimal("102.00"),
        total_amount=Decimal("1122.00"),
        line_items=[
            LineItem(line_number=1, item_code="SKU-001", description="Pallet Wrapping Film", quantity=Decimal("50"),
                     unit_price=Decimal("12.00"), line_total=Decimal("600.00")),
            LineItem(line_number=2, item_code="SKU-002", description="Industrial Gloves", quantity=Decimal("120"),
                     unit_price=Decimal("3.50"), line_total=Decimal("420.00")),
        ],
    )
    values.update(overrides)
    return ParsedInvoice(**values)


def data_check(rules, inv, **kwargs):
    defaults = dict(today=TODAY, duplicate_invoice_ids=[], ocr_confidence=None, translation=NO_TRANSLATION)
    return validate_invoice_data(inv, rules, **{**defaults, **kwargs})


# ------------------------------------------------------------- data checks
def test_consistent_invoice_has_no_data_findings(rules):
    result = data_check(rules, invoice())
    assert result.findings == [] and result.missing_fields == []


def test_missing_required_fields_are_listed(rules):
    inv = invoice(invoice_number=None, currency=None)
    inv.line_items[0].unit_price = None
    result = data_check(rules, inv)
    assert result.missing_fields == ["invoice_number", "currency", "line_items[1].unit_price"]


def test_line_subtotal_tax_and_total_arithmetic(rules):
    inv = invoice(subtotal_amount=Decimal("1000.00"), tax_amount=Decimal("120.00"), total_amount=Decimal("1500.00"))
    inv.line_items[0].line_total = Decimal("650.00")
    codes = {f.rule_code: f for f in data_check(rules, inv).findings}
    assert set(codes) == {"line_total_mismatch", "subtotal_mismatch", "tax_mismatch", "total_mismatch"}
    assert codes["line_total_mismatch"].expected_value == "600.00"
    assert codes["tax_mismatch"].expected_value == "100.00"


def test_unsupported_currency_and_future_date(rules):
    inv = invoice(currency="VND", invoice_date=TODAY + timedelta(days=30))
    codes = {f.rule_code for f in data_check(rules, inv).findings}
    assert {"unsupported_currency", "future_date"} <= codes


@pytest.mark.parametrize("translation, ocr, expected", [
    ({"status": "unavailable", "confidence": None, "note": "no model"}, None, "translation_unavailable"),
    ({"status": "translated", "confidence": 0.5}, None, "low_translation_confidence"),
    (NO_TRANSLATION, 40.0, "low_ocr_confidence"),
])
def test_quality_gates(rules, translation, ocr, expected):
    codes = {f.rule_code for f in data_check(rules, invoice(), translation=translation, ocr_confidence=ocr).findings}
    assert expected in codes


def test_duplicate_invoice_number_is_flagged(rules):
    findings = data_check(rules, invoice(), duplicate_invoice_ids=["abc"]).findings
    assert [f.rule_code for f in findings] == ["duplicate_invoice_number"]


# --------------------------------------------------------- business checks
PO_1001 = {
    "po_number": "PO-1001", "vendor_id": "VEND-001", "currency": "USD", "po_date": "2025-03-01", "status": "open",
    "line_items": [
        {"line_number": 1, "item_code": "SKU-001", "description": "Pallet Wrapping Film", "quantity": "50", "unit_price": "12.00"},
        {"line_number": 2, "item_code": "SKU-002", "description": "Industrial Gloves", "quantity": "120", "unit_price": "3.00"},
        {"line_number": 3, "item_code": "SKU-003", "description": "Safety Helmets", "quantity": "30", "unit_price": "15.00"},
    ],
}


class FakeErp:
    def __init__(self, po=PO_1001, available=True):
        self.po, self.available, self.calls = po, available, []

    def purchase_order(self, number):
        self.calls.append(("po", number))
        if not self.available:
            raise ErpUnavailableError("down")
        return self.po if self.po and number == self.po["po_number"] else None

    def vendor(self, vendor_id):
        self.calls.append(("vendor", vendor_id))
        return {"vendor_id": vendor_id, "vendor_name": "Global Logistics Ltd", "country": "UK", "currency": "USD"}

    def sku(self, code):
        self.calls.append(("sku", code))
        return {"item_code": code, "description": "x", "category": None, "uom": None, "tax_rate_pct": "10.00"}


def test_unit_price_deviation_beyond_tolerance(rules):
    result = validate_against_erp(invoice(), rules, FakeErp())
    assert result.completed
    [finding] = result.findings
    assert (finding.rule_code, finding.line_number, finding.invoice_value, finding.erp_value) == ("unit_price_mismatch", 2, "3.5", "3")
    assert finding.deviation_pct == Decimal("16.6667") and finding.severity == Severity.MEDIUM
    assert any("not invoiced" in note for note in result.notes)  # SKU-003 was ordered but not billed


def test_all_erp_data_comes_through_the_client(rules):
    erp = FakeErp()
    validate_against_erp(invoice(), rules, erp)
    assert [kind for kind, _ in erp.calls] == ["po", "vendor", "sku", "sku"]


def test_unknown_po_and_currency_mismatch(rules):
    assert [f.rule_code for f in validate_against_erp(invoice(po_number="PO-9"), rules, FakeErp()).findings] == ["unknown_po"]
    assert "currency_mismatch" in {f.rule_code for f in validate_against_erp(invoice(currency="EUR"), rules, FakeErp()).findings}


def test_over_billed_quantity_is_high_severity(rules):
    inv = invoice()
    inv.line_items[0].quantity = Decimal("60")
    finding = next(f for f in validate_against_erp(inv, rules, FakeErp()).findings if f.rule_code == "quantity_mismatch")
    assert finding.severity == Severity.HIGH


def test_line_without_code_is_matched_by_description(rules):
    inv = invoice()
    inv.line_items[1].item_code = None
    inv.line_items[1].description = "Industrial gloves"
    result = validate_against_erp(inv, rules, FakeErp())
    assert any("matched PO item SKU-002 by description similarity" in note for note in result.notes)


def test_unmatched_line_uses_matcher_then_flags(rules):
    class Matcher:
        def __init__(self, answer):
            self.answer = answer

        def match(self, item, po_lines):
            return self.answer

    inv = invoice()
    inv.line_items[1].item_code, inv.line_items[1].description = None, "Handschuhe"
    assert "line_not_on_po" in {f.rule_code for f in validate_against_erp(inv, rules, FakeErp(), Matcher(None)).findings}
    matched = validate_against_erp(inv, rules, FakeErp(), Matcher(2))
    assert any("LLM description match" in note for note in matched.notes)


def test_vendor_names_are_compared_without_legal_suffixes():
    assert normalise_name("Transporte Ibérico S.A.") == normalise_name("Transporte Iberico")


def test_erp_outage_marks_validation_incomplete(rules):
    result = validate_against_erp(invoice(), rules, FakeErp(available=False))
    assert not result.completed and "unavailable" in result.notes[0]


def test_no_po_number_skips_erp(rules):
    erp = FakeErp()
    assert not validate_against_erp(invoice(po_number=None), rules, erp).completed
    assert erp.calls == []


# ---------------------------------------------------------------- decision
def test_rules_yml_is_mapped_onto_engine_fields(rules):
    assert rules.required_fields.header == ["invoice_number", "invoice_date", "vendor_name", "currency", "total_amount"]
    assert rules.required_fields.line_item == ["item_code", "description", "quantity", "unit_price", "line_total"]
    assert rules.erp_tolerances.unit_price_pct == Decimal("5") and rules.erp_tolerances.quantity_pct == Decimal("0")
    assert rules.arithmetic.tax_tolerance_pct == Decimal("2") and rules.arithmetic.line_total_tolerance_pct == Decimal("1")
    assert rules.quality.min_translation_confidence == 0.95
    assert (rules.policies.missing_field, rules.policies.total_mismatch, rules.policies.invalid_currency) == ("flag", "manual_review", "reject")
    assert rules.dates.stale_after_days == 365 and "%d-%b-%Y" in rules.dates.accepted_formats
    assert rules.reporting.output_dir == "./outputs/reports"


def test_decisions_follow_rules_yml_policies(rules):
    approve, review, reject = Recommendation.APPROVE, Recommendation.REVIEW, Recommendation.REJECT
    assert decide([], [], True, rules) == (approve, ValidationStatus.PASSED)
    assert decide([], ["currency"], True, rules) == (review, ValidationStatus.PARTIAL)  # missing_field_action: flag
    assert decide([], [], False, rules) == (review, ValidationStatus.PARTIAL)           # ERP check could not run

    price = validate_against_erp(invoice(), rules, FakeErp()).findings
    assert decide(price, [], True, rules) == (review, ValidationStatus.PARTIAL)

    inv = invoice()
    inv.line_items[1].unit_price = Decimal("9.00")  # 200 % above the PO price: high severity, still a human decision
    assert decide(validate_against_erp(inv, rules, FakeErp()).findings, [], True, rules) == (review, ValidationStatus.FAILED)

    unknown_po = validate_against_erp(invoice(po_number="PO-9"), rules, FakeErp()).findings
    assert decide(unknown_po, [], True, rules) == (review, ValidationStatus.FAILED)

    arithmetic = data_check(rules, invoice(total_amount=Decimal("1500.00"))).findings
    assert decide(arithmetic, [], True, rules)[0] == review  # total_mismatch_action: manual_review

    currency = data_check(rules, invoice(currency="VND")).findings
    assert decide(currency, [], True, rules) == (reject, ValidationStatus.FAILED)  # invalid_currency_action: reject


def test_policies_can_be_changed_in_rules_yml(rules):
    stricter = rules.model_copy(update={"policies": rules.policies.model_copy(update={"missing_field": "reject", "invalid_currency": "manual_review"})})
    assert decide([], ["invoice_number"], True, stricter)[0] == Recommendation.REJECT
    currency = data_check(rules, invoice(currency="VND")).findings
    assert decide(currency, [], True, stricter)[0] == Recommendation.REVIEW


def _report():
    return {
        "invoice_id": "x", "run": {"number": 1, "trigger": "initial"}, "file": {"name": "a.pdf", "checksum": "0" * 64, "extraction_method": "docx", "ocr_confidence": None},
        "language": {"source_language": "de", "translation_status": "translated", "translation_confidence": 0.97},
        "invoice": invoice(vendor_name="<script>alert(1)</script>").model_dump(mode="json", exclude={"extras"}),
        "recommendation": "review", "validation_status": "partial", "summary": "s", "summary_source": "rules",
        "discrepancy_summary": {"total": 1, "high": 0, "medium": 1, "low": 0},
        "discrepancies": [{"severity": "medium", "message": "Unit <b>price</b>", "field_name": "unit_price", "line_number": 2,
                           "invoice_value": "3.5", "erp_value": "3", "expected_value": None, "deviation_pct": "16.6667"}],
        "missing_fields": [], "notes": [], "erp": {}, "corrections_applied": [], "generated_at": "now",
    }


def test_html_report_escapes_document_content(rules):
    html = render_html(_report(), rules.reporting)
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html
    assert "Unit &lt;b&gt;price&lt;/b&gt;" in html and "16.67%" in html and "0.970" in html


def test_html_report_sections_follow_reporting_switches(rules):
    quiet = rules.reporting.model_copy(update={"include_translation_confidence": False, "include_discrepancy_summary": False})
    html = render_html(_report(), quiet)
    assert "Translation confidence" not in html and "<h2>Discrepancies</h2>" not in html


# ============================================================================
# Corrections and rag
# ============================================================================


# ------------------------------------------------------------- corrections
@pytest.mark.parametrize("field, value, expected", [
    ("currency", " usd ", "USD"),
    ("invoice_date", "2025-05-25", "2025-05-25"),
    ("total_amount", "1,617.00", "1617.00"),
    ("line_items[2].unit_price", "3.00", "3.00"),
    ("line_items[1].item_code", "SKU-401", "SKU-401"),
])
def test_valid_corrections(field, value, expected):
    assert normalise_correction(field, value) == expected


@pytest.mark.parametrize("field, value", [
    ("currency", "dollars"), ("invoice_date", "25/05/2025"), ("total_amount", "abc"),
    ("raw_extracted_text", "x"), ("line_items[1].colour", "red"), ("vendor_name", "  "),
])
def test_invalid_corrections(field, value):
    with pytest.raises(InvalidCorrectionError):
        normalise_correction(field, value)


def test_latest_correction_wins_and_original_is_untouched():
    original = ParsedInvoice(currency=None, invoice_date=date(2025, 1, 1),
                             line_items=[LineItem(line_number=1, unit_price=Decimal("3.50"))])
    corrections = [
        {"field_name": "currency", "corrected_value": "EUR", "original_value": None, "corrected_by": "a", "corrected_at": "t1"},
        {"field_name": "currency", "corrected_value": "USD", "original_value": None, "corrected_by": "b", "corrected_at": "t2"},
        {"field_name": "line_items[1].unit_price", "corrected_value": "3.00", "original_value": "3.50", "corrected_by": "b", "corrected_at": "t2"},
    ]
    corrected, applied = apply_corrections(original, corrections)
    assert corrected.currency == "USD" and corrected.line_items[0].unit_price == Decimal("3.00")
    assert original.currency is None and original.line_items[0].unit_price == Decimal("3.50")
    assert {c["field_name"] for c in applied} == {"currency", "line_items[1].unit_price"}
    assert current_value(original, "line_items[1].unit_price") == Decimal("3.50")


# --------------------------------------------------------------- model I/O
def test_json_is_extracted_from_chatty_model_output():
    assert parse_json_object('Sure! ```json\n{"translation": "Hi", "confidence": 0.9}\n```') == {"translation": "Hi", "confidence": 0.9}
    with pytest.raises(ModelCallError):
        parse_json_object("no json here")


def test_cache_keys_are_stable_and_namespaced():
    assert cache_key("llm", "m", [{"role": "user", "content": "x"}]) == cache_key("llm", "m", [{"role": "user", "content": "x"}])
    assert cache_key("llm", "a").startswith("llm:") and cache_key("llm", "a") != cache_key("llm", "b")


# ---------------------------------------------------------------- indexing
def test_chunks_overlap_and_cover_all_lines():
    text = "\n".join(f"line {i} " + "x" * 80 for i in range(40))
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(f"line {i} " in "\n".join(chunks) for i in range(40))
    assert chunks[0].splitlines()[-1] == chunks[1].splitlines()[0]  # overlap carries context across chunks


def test_report_text_mentions_reasons():
    text = report_text({
        "invoice": {"invoice_number": "INV-1", "vendor_name": "V", "po_number": "PO-1", "total_amount": "1", "currency": "USD", "invoice_date": "2025-01-01"},
        "run": {"number": 2, "trigger": "revalidation"}, "recommendation": "review", "validation_status": "partial", "summary": "S",
        "discrepancies": [{"severity": "medium", "message": "Unit price deviates"}], "missing_fields": ["currency"], "notes": [],
        "corrections_applied": [{"field_name": "currency", "original_value": None, "corrected_value": "USD", "corrected_by": "ann"}],
        "language": {},
    })
    assert "Unit price deviates" in text and "Missing fields: currency" in text and "ann" in text


# ------------------------------------------------------ structured routing
class FakeRepository:
    vendors = ["Global Logistics Ltd", "HafenLogistik GmbH"]

    def __init__(self):
        self.sql = []

    def query(self, sql, params=()):
        self.sql.append((sql, params))
        if "DISTINCT vendor_name" in sql:
            needle = params[0].strip("%").lower()
            return [{"vendor_name": v} for v in self.vendors if needle in v.lower()]
        if "sum(total_amount)" in sql:
            return [{"currency": "USD", "invoices": 2, "total": Decimal("10.00")}]
        return [{"invoice_number": "INV-1", "vendor_name": "Global Logistics Ltd", "invoice_date": None,
                 "total_amount": Decimal("1"), "currency": "USD", "recommendation": "reject"}]


@pytest.mark.parametrize("question, routed", [
    ("How many invoices were rejected?", True),
    ("how many rejected invoices are there", True),
    ("List invoices from HafenLogistik", True),
    ("What is the total amount invoiced by approved invoices?", True),
    ("Which invoices need manual review?", True),
    ("Why was INV-1001 rejected?", False),
    ("Which vendor sent the Spanish invoice and what did it contain?", False),
    ("List invoices from Unknown Vendor Inc", False),
    ("What did the German invoice charge for safety vests?", False),
])
def test_structured_routing(question, routed):
    assert (try_structured_answer(question, FakeRepository()) is not None) is routed


def test_structured_answer_filters_by_vendor_and_decision():
    repository = FakeRepository()
    answer = try_structured_answer("How many rejected invoices are there from Global Logistics?", repository)
    sql, params = repository.sql[-1]
    assert "audit.invoice_overview" in sql and params == ("Global Logistics Ltd", "reject")
    assert answer.answer == "There is 1 rejected invoice from Global Logistics Ltd."


# --------------------------------------------------------------- RAG graph
def test_rerank_prefers_reports_for_why_questions():
    candidates = [
        {"chunk_text": "Invoice text about gloves", "source_type": "invoice", "score": 0.80, "invoice_id": "a"},
        {"chunk_text": "Report: unit price mismatch on gloves", "source_type": "report", "score": 0.75, "invoice_id": "a"},
        {"chunk_text": "Invoice text about gloves", "source_type": "invoice", "score": 0.79, "invoice_id": "a"},
    ]
    ranked = rerank("Why were the gloves flagged?", candidates, top_k=5)
    assert ranked[0]["source_type"] == "report" and len(ranked) == 2  # duplicate text removed


class ScriptedGateway:
    """Returns judge scores from a script so the reflection loop can be tested deterministically."""

    embeddings_configured = True

    def __init__(self, judge_scores):
        self.judge_scores = list(judge_scores)
        self.queries = []

    def is_configured(self, role):
        return True

    def embed(self, texts):
        self.queries.extend(texts)
        return [[0.1, 0.2]]

    def complete(self, role, messages, **kwargs):
        prompt = messages[-1]["content"]
        return "rewritten query" if "previous search" in prompt else "answer text"

    def complete_json(self, role, messages, **kwargs):
        score = self.judge_scores.pop(0)
        return {"answer_relevance": score, "groundedness": score, "context_relevance": score, "feedback": "more detail"}


class ScriptedEvaluator:
    """Stands in for the ragas-based Reflection Agent with scripted triad scores."""

    def __init__(self, scores):
        self.scores = list(scores)

    def evaluate(self, question, contexts, answer):
        from rag import Evaluation

        score = self.scores.pop(0)
        return Evaluation(scores={"answer_relevance": score, "groundedness": score, "context_relevance": score, "average": score},
                          feedback="more detail", evaluator="scripted")


class StubIndex:
    def __init__(self):
        self.limits = []

    def point_count(self):
        return 3

    def search(self, vector, *, limit, invoice_id=None, vendor=None):
        self.limits.append(limit)
        return [{"chunk_text": "context", "source_type": "report", "score": 0.9, "invoice_id": "a", "invoice_number": "INV-1"}]


class NullCache:
    def __init__(self):
        self.stored = {}

    def get_json(self, key):
        return self.stored.get(key)

    def set_json(self, key, value, ttl):
        self.stored[key] = value


def make_pipeline(scores):
    from settings import Settings

    gateway, index, cache = ScriptedGateway([]), StubIndex(), NullCache()
    evaluator = ScriptedEvaluator(scores)
    pipeline = RagPipeline(Settings(agent_db_name="t", agent_db_user="t", agent_db_password="t"), gateway, index, cache,
                           FakeRepository(), evaluator)
    return pipeline, gateway, index, cache, evaluator


def test_answer_above_threshold_is_accepted_first_time_and_cached():
    pipeline, gateway, index, cache, evaluator = make_pipeline([0.9])
    result = pipeline.ask("Why was it flagged?")
    assert result["accepted"] and len(result["attempts"]) == 1 and not result["cached"]
    assert pipeline.ask("Why was it flagged?")["cached"]  # served from Redis, no further model calls
    assert evaluator.scores == []


def test_low_scores_retry_with_rewritten_query_up_to_three_times():
    pipeline, gateway, index, cache, _ = make_pipeline([0.2, 0.3, 0.4, 0.5])
    result = pipeline.ask("Why was it flagged?")
    assert not result["accepted"] and len(result["attempts"]) == 4  # first try plus three retries
    assert result["scores"]["average"] == 0.5  # the best attempt is returned
    assert gateway.queries[1:] == ["rewritten query"] * 3
    assert index.limits == sorted(index.limits) and index.limits[0] < index.limits[-1]  # wider net each retry
    assert cache.stored == {}  # answers that failed the quality bar are not cached


def test_retry_stops_once_threshold_is_exceeded():
    pipeline, *_ = make_pipeline([0.5, 0.71])
    result = pipeline.ask("Why was it flagged?")
    assert result["accepted"] and len(result["attempts"]) == 2


def test_threshold_must_be_exceeded_not_just_met():
    pipeline, *_ = make_pipeline([0.7, 0.7, 0.7, 0.7])
    assert not pipeline.ask("Why was it flagged?")["accepted"]


# ------------------------------------------------------------- reflection
def test_reflection_falls_back_to_llm_judge_when_ragas_fails():
    from rag import TriadEvaluator

    class BrokenRagas(TriadEvaluator):
        def _evaluate_with_ragas(self, question, contexts, answer):
            raise RuntimeError("ragas unavailable")

    evaluation = BrokenRagas(ScriptedGateway([0.8])).evaluate("q", ["context"], "answer")
    assert evaluation.evaluator == "llm-judge" and evaluation.scores["average"] == 0.8


def test_reflection_reports_failure_when_no_evaluator_works():
    from rag import TriadEvaluator

    class Nothing(TriadEvaluator):
        def _evaluate_with_ragas(self, question, contexts, answer):
            raise RuntimeError("ragas unavailable")

    class NoJudge(ScriptedGateway):
        def complete_json(self, role, messages, **kwargs):
            raise ModelCallError("down")

    evaluation = Nothing(NoJudge([])).evaluate("q", ["c"], "a")
    assert evaluation.evaluator == "none" and evaluation.scores["average"] == 0.0


# ============================================================================
# Checkpointer postgres
# ============================================================================


requires_database = pytest.mark.skipif(not os.getenv("CHECKPOINT_TEST_DB_PASSWORD"), reason="CHECKPOINT_TEST_DB_PASSWORD not set")


@pytest.fixture
def saver():
    url = URL.create("postgresql+psycopg", username=os.getenv("CHECKPOINT_TEST_DB_USER", "agent_svc"),
                     password=os.environ["CHECKPOINT_TEST_DB_PASSWORD"], host=os.getenv("CHECKPOINT_TEST_DB_HOST", "localhost"),
                     port=int(os.getenv("CHECKPOINT_TEST_DB_PORT", "5432")), database=os.getenv("CHECKPOINT_TEST_DB_NAME", "invoice_auditor"),
                     query={"options": "-c search_path=langgraph"})
    database = Database(url, autocommit=True)
    checkpointer = PostgresCheckpointSaver(database)
    checkpointer.setup()
    yield checkpointer
    database.close()


class State(TypedDict, total=False):
    value: int
    steps: list[str]


@requires_database
def test_failed_run_resumes_from_last_completed_step(saver):
    calls = {"first": 0}
    fail = {"second": True}

    def first(state):
        calls["first"] += 1
        return {"value": state["value"] + 1, "steps": ["first"]}

    def second(state):
        if fail["second"]:
            raise RuntimeError("simulated outage")
        return {"value": state["value"] * 10, "steps": state["steps"] + ["second"]}

    graph = StateGraph(State)
    graph.add_node("first", first)
    graph.add_node("second", second)
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    app = graph.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}

    with pytest.raises(RuntimeError):
        app.invoke({"value": 1}, config)
    snapshot = app.get_state(config)
    assert snapshot.values == {"value": 2, "steps": ["first"]} and snapshot.next == ("second",)

    fail["second"] = False
    assert app.invoke(None, config) == {"value": 20, "steps": ["first", "second"]}
    assert calls["first"] == 1  # the completed step was not repeated
    assert len(list(app.get_state_history(config))) >= 3

    saver.delete_thread(config["configurable"]["thread_id"])
    assert app.get_state(config).values == {}
