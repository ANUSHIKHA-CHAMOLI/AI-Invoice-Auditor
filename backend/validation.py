"""Validation agents: the mock-erp HTTP client, Invoice Data Validation, Business Validation, and auditor corrections.
"""

from __future__ import annotations

import httpx
import logging
import re
import unicodedata
from typing import Any, Protocol
from urllib.parse import quote
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from database import CheckSource, Finding, LineItem, ParsedInvoice, Severity
from settings import Rules
from llm import LlmGateway, ModelCallError, ModelNotConfiguredError, ModelRole, messages


# ============================================================================
# HTTP client for the mock-erp service. The agent never reads ERP tables directly.
# ============================================================================

class ErpUnavailableError(RuntimeError):
    pass


class ErpClient:
    def __init__(self, base_url: str, timeout_seconds: float = 10.0) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_seconds)

    def health(self) -> None:
        self._get("/health")

    def purchase_order(self, po_number: str) -> dict[str, Any] | None:
        return self._get(f"/po/{quote(po_number, safe='')}")

    def vendor(self, vendor_id: str) -> dict[str, Any] | None:
        return self._get(f"/vendor/{quote(vendor_id, safe='')}")

    def sku(self, sku_code: str) -> dict[str, Any] | None:
        return self._get(f"/sku/{quote(sku_code, safe='')}")

    def _get(self, path: str) -> dict[str, Any] | None:
        try:
            response = self._client.get(path)
        except httpx.HTTPError as exc:
            raise ErpUnavailableError(f"mock-erp unreachable ({path}): {exc}") from exc
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise ErpUnavailableError(f"mock-erp returned HTTP {response.status_code} for {path}")
        return response.json()


# ============================================================================
# Invoice Data Validation Agent: completeness and internal arithmetic.
#
# Uses only the invoice itself and config/rules.yml; no ERP data and no LLM,
# so every finding is reproducible from the stored values.
# ============================================================================

HUNDRED = Decimal(100)


@dataclass
class DataValidationResult:
    findings: list[Finding] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def deviation_pct(actual: Decimal, expected: Decimal) -> Decimal:
    if expected == 0:
        return Decimal(0) if actual == 0 else HUNDRED
    return (abs(actual - expected) / abs(expected) * HUNDRED).quantize(Decimal("0.0001"))


def _money(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01'))}"


def effective_line_total(item: LineItem) -> Decimal | None:
    if item.line_total is not None:
        return item.line_total
    if item.quantity is not None and item.unit_price is not None:
        return item.quantity * item.unit_price
    return None


def validate_invoice_data(
    invoice: ParsedInvoice,
    rules: Rules,
    *,
    today: date,
    duplicate_invoice_ids: list[str],
    ocr_confidence: float | None,
    translation: dict,
) -> DataValidationResult:
    result = DataValidationResult()
    _check_completeness(invoice, rules, result)
    _check_currency(invoice, rules, result)
    _check_line_arithmetic(invoice, rules, result)
    _check_totals(invoice, rules, result)
    _check_dates(invoice, rules, today, result)
    _check_quality(rules, ocr_confidence, translation, result)

    if duplicate_invoice_ids and invoice.invoice_number:
        result.findings.append(Finding(
            check_source=CheckSource.DATA, rule_code="duplicate_invoice_number", field_name="invoice_number",
            severity=Severity.HIGH, invoice_value=invoice.invoice_number,
            message=(f"Invoice number {invoice.invoice_number} from this vendor already exists in the audit trail "
                     f"({len(duplicate_invoice_ids)} earlier file(s)); possible duplicate submission."),
        ))
    return result


def _check_completeness(invoice: ParsedInvoice, rules: Rules, result: DataValidationResult) -> None:
    for name in rules.required_fields.header:
        if getattr(invoice, name, None) in (None, ""):
            result.missing_fields.append(name)
    if not invoice.line_items:
        result.missing_fields.append("line_items")
        return
    for item in invoice.line_items:
        for name in rules.required_fields.line_item:
            if getattr(item, name, None) in (None, ""):
                result.missing_fields.append(f"line_items[{item.line_number}].{name}")


def _check_currency(invoice: ParsedInvoice, rules: Rules, result: DataValidationResult) -> None:
    if invoice.currency and invoice.currency not in rules.accepted_currencies:
        result.findings.append(Finding(
            check_source=CheckSource.DATA, rule_code="unsupported_currency", field_name="currency",
            severity=Severity.HIGH, invoice_value=invoice.currency,
            expected_value=", ".join(rules.accepted_currencies),
            message=f"Currency {invoice.currency} is not an accepted invoicing currency.",
        ))


def _check_line_arithmetic(invoice: ParsedInvoice, rules: Rules, result: DataValidationResult) -> None:
    tolerance = rules.arithmetic.line_total_tolerance_pct
    for item in invoice.line_items:
        if None in (item.quantity, item.unit_price, item.line_total):
            continue
        expected = item.quantity * item.unit_price
        deviation = deviation_pct(item.line_total, expected)
        if deviation > tolerance:
            result.findings.append(Finding(
                check_source=CheckSource.DATA, rule_code="line_total_mismatch", field_name="line_total",
                line_number=item.line_number, severity=Severity.MEDIUM,
                invoice_value=_money(item.line_total), expected_value=_money(expected), deviation_pct=deviation,
                message=f"Line {item.line_number}: {item.quantity} x {item.unit_price} = {_money(expected)}, invoice states {_money(item.line_total)}.",
            ))


def _check_totals(invoice: ParsedInvoice, rules: Rules, result: DataValidationResult) -> None:
    arithmetic = rules.arithmetic
    line_totals = [effective_line_total(item) for item in invoice.line_items]
    lines_sum = sum(line_totals, Decimal(0)) if line_totals and None not in line_totals else None

    if lines_sum is not None and invoice.subtotal_amount is not None:
        deviation = deviation_pct(invoice.subtotal_amount, lines_sum)
        if deviation > arithmetic.subtotal_tolerance_pct:
            result.findings.append(Finding(
                check_source=CheckSource.DATA, rule_code="subtotal_mismatch", field_name="subtotal_amount",
                severity=Severity.MEDIUM, invoice_value=_money(invoice.subtotal_amount),
                expected_value=_money(lines_sum), deviation_pct=deviation,
                message=f"Line items add up to {_money(lines_sum)} but the subtotal is {_money(invoice.subtotal_amount)}.",
            ))

    if invoice.subtotal_amount is not None and invoice.tax_rate_pct is not None and invoice.tax_amount is not None:
        expected_tax = invoice.subtotal_amount * invoice.tax_rate_pct / HUNDRED
        deviation = deviation_pct(invoice.tax_amount, expected_tax)
        if deviation > arithmetic.tax_tolerance_pct:
            result.findings.append(Finding(
                check_source=CheckSource.DATA, rule_code="tax_mismatch", field_name="tax_amount",
                severity=Severity.MEDIUM, invoice_value=_money(invoice.tax_amount),
                expected_value=_money(expected_tax), deviation_pct=deviation,
                message=f"{invoice.tax_rate_pct}% of {_money(invoice.subtotal_amount)} is {_money(expected_tax)}, invoice states {_money(invoice.tax_amount)}.",
            ))

    base = invoice.subtotal_amount if invoice.subtotal_amount is not None else lines_sum
    if base is not None and invoice.total_amount is not None:
        expected_total = base + (invoice.tax_amount or Decimal(0))
        deviation = deviation_pct(invoice.total_amount, expected_total)
        if deviation > arithmetic.total_tolerance_pct:
            result.findings.append(Finding(
                check_source=CheckSource.DATA, rule_code="total_mismatch", field_name="total_amount",
                severity=Severity.HIGH, invoice_value=_money(invoice.total_amount),
                expected_value=_money(expected_total), deviation_pct=deviation,
                message=f"Subtotal plus tax is {_money(expected_total)} but the invoice total is {_money(invoice.total_amount)}.",
            ))


def _check_dates(invoice: ParsedInvoice, rules: Rules, today: date, result: DataValidationResult) -> None:
    if invoice.invoice_date is None:
        return
    if invoice.invoice_date > today + timedelta(days=rules.dates.max_future_days):
        result.findings.append(Finding(
            check_source=CheckSource.DATA, rule_code="future_date", field_name="invoice_date",
            severity=Severity.HIGH, invoice_value=invoice.invoice_date.isoformat(),
            message=f"Invoice is dated {invoice.invoice_date.isoformat()}, more than {rules.dates.max_future_days} days in the future.",
        ))
    elif invoice.invoice_date < today - timedelta(days=rules.dates.stale_after_days):
        result.findings.append(Finding(
            check_source=CheckSource.DATA, rule_code="stale_date", field_name="invoice_date",
            severity=Severity.LOW, invoice_value=invoice.invoice_date.isoformat(),
            message=f"Invoice is older than {rules.dates.stale_after_days} days.",
        ))


def _check_quality(rules: Rules, ocr_confidence: float | None, translation: dict, result: DataValidationResult) -> None:
    if ocr_confidence is not None and ocr_confidence < rules.quality.min_ocr_confidence:
        result.findings.append(Finding(
            check_source=CheckSource.DATA, rule_code="low_ocr_confidence", field_name="raw_extracted_text",
            severity=Severity.MEDIUM, invoice_value=f"{ocr_confidence:.1f}",
            expected_value=f">= {rules.quality.min_ocr_confidence}",
            message=f"OCR confidence {ocr_confidence:.1f} is below {rules.quality.min_ocr_confidence}; values may be misread.",
        ))

    status = translation.get("status")
    if status in {"unavailable", "failed"}:
        result.findings.append(Finding(
            check_source=CheckSource.DATA, rule_code="translation_unavailable", field_name="translated_text",
            severity=Severity.MEDIUM,
            message="The invoice is not in English and could not be translated: " + (translation.get("note") or status),
        ))
    elif status == "translated" and (translation.get("confidence") or 0) < rules.quality.min_translation_confidence:
        result.findings.append(Finding(
            check_source=CheckSource.DATA, rule_code="low_translation_confidence", field_name="translated_text",
            severity=Severity.MEDIUM, invoice_value=f"{translation.get('confidence'):.3f}",
            expected_value=f">= {rules.quality.min_translation_confidence}",
            message=(f"Translation confidence {translation.get('confidence'):.3f} is below the auto-approve threshold "
                     f"{rules.quality.min_translation_confidence}; a human should check the translation."),
        ))


# ============================================================================
# Business Validation Agent: compares the invoice with ERP master data.
#
# All ERP data is fetched over HTTP from mock-erp (/po, /vendor, /sku). The
# comparisons themselves are deterministic. The LLM is used for one narrow job:
# matching an invoice line that has no item code to a PO line, when plain
# string similarity is not enough (for example a description in another
# language). That match is recorded in the notes so an auditor can see it.
# ============================================================================

logger = logging.getLogger(__name__)

_LEGAL_SUFFIXES = re.compile(r"\b(ltd|limited|gmbh|ag|inc|llc|co|corp|company|s\.?a\.?|s\.?l\.?|pvt|private|plc)\b\.?", re.IGNORECASE)


class LineMatcher(Protocol):
    def match(self, item: LineItem, po_lines: list[dict[str, Any]]) -> int | None: ...


@dataclass
class BusinessValidationResult:
    completed: bool
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    erp_snapshot: dict[str, Any] = field(default_factory=dict)


def normalise_name(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    without_suffix = _LEGAL_SUFFIXES.sub(" ", ascii_name.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", without_suffix).split())


def similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, normalise_name(left), normalise_name(right)).ratio()


class LlmLineMatcher:
    def __init__(self, gateway: LlmGateway) -> None:
        self._gateway = gateway

    def match(self, item: LineItem, po_lines: list[dict[str, Any]]) -> int | None:
        if not self._gateway.is_configured(ModelRole.REASONING):
            return None
        listing = "\n".join(f"{line['line_number']}: {line['description']} (qty {line['quantity']}, unit price {line['unit_price']})" for line in po_lines)
        try:
            payload = self._gateway.complete_json(ModelRole.REASONING, messages(
                "line_matcher", "match_line",
                description=item.description, quantity=item.quantity, unit_price=item.unit_price, po_lines=listing,
            ), max_tokens=100)
        except (ModelCallError, ModelNotConfiguredError) as exc:
            logger.warning("LLM line matching failed: %s", exc)
            return None
        value = payload.get("line_number")
        valid_numbers = {line["line_number"] for line in po_lines}
        return value if isinstance(value, int) and value in valid_numbers else None


def validate_against_erp(invoice: ParsedInvoice, rules: Rules, erp: ErpClient, matcher: LineMatcher | None = None) -> BusinessValidationResult:
    if not invoice.po_number:
        return BusinessValidationResult(completed=False, notes=["No purchase order number on the invoice; ERP comparison was not possible."])
    try:
        return _validate(invoice, rules, erp, matcher)
    except ErpUnavailableError as exc:
        logger.error("ERP validation could not complete: %s", exc)
        return BusinessValidationResult(completed=False, notes=[f"ERP service unavailable; business validation incomplete ({exc})."])


def _validate(invoice: ParsedInvoice, rules: Rules, erp: ErpClient, matcher: LineMatcher | None) -> BusinessValidationResult:
    tolerances = rules.erp_tolerances
    result = BusinessValidationResult(completed=True)

    po = erp.purchase_order(invoice.po_number)
    if po is None:
        result.findings.append(Finding(
            check_source=CheckSource.BUSINESS, rule_code="unknown_po", field_name="po_number", severity=Severity.HIGH,
            invoice_value=invoice.po_number, erp_value="not found",
            message=f"Purchase order {invoice.po_number} does not exist in the ERP.",
        ))
        return result
    result.erp_snapshot["purchase_order"] = po

    vendor = erp.vendor(po["vendor_id"])
    result.erp_snapshot["vendor"] = vendor
    if vendor and invoice.vendor_name:
        score = similarity(invoice.vendor_name, vendor["vendor_name"])
        if score < tolerances.vendor_name_similarity:
            result.findings.append(Finding(
                check_source=CheckSource.BUSINESS, rule_code="vendor_mismatch", field_name="vendor_name", severity=Severity.HIGH,
                invoice_value=invoice.vendor_name, erp_value=vendor["vendor_name"],
                message=f"Invoice vendor does not match the PO vendor {vendor['vendor_id']} (similarity {score:.2f}).",
            ))

    if invoice.currency and invoice.currency != po["currency"]:
        result.findings.append(Finding(
            check_source=CheckSource.BUSINESS, rule_code="currency_mismatch", field_name="currency", severity=Severity.HIGH,
            invoice_value=invoice.currency, erp_value=po["currency"],
            message=f"Invoice is in {invoice.currency} but PO {po['po_number']} is in {po['currency']}.",
        ))
    elif not invoice.currency:
        result.notes.append(f"Invoice currency is missing; PO {po['po_number']} is in {po['currency']}.")

    matched_codes = _compare_lines(invoice, po, rules, matcher, result)
    _compare_tax_rate(invoice, matched_codes, rules, erp, result)
    return result


def _compare_lines(invoice: ParsedInvoice, po: dict[str, Any], rules: Rules, matcher: LineMatcher | None, result: BusinessValidationResult) -> list[str]:
    tolerances = rules.erp_tolerances
    po_lines = po["line_items"]
    by_code = {line["item_code"].upper(): line for line in po_lines}
    used: set[int] = set()
    matched_codes: list[str] = []

    for item in invoice.line_items:
        po_line, method = None, None
        if item.item_code:
            po_line, method = by_code.get(item.item_code.upper()), "item code"
        elif item.description:
            best = max(po_lines, key=lambda line: similarity(item.description, line["description"]), default=None)
            if best and similarity(item.description, best["description"]) >= tolerances.description_match_similarity:
                po_line, method = best, "description similarity"
            elif matcher and (number := matcher.match(item, po_lines)) is not None:
                po_line, method = next(line for line in po_lines if line["line_number"] == number), "LLM description match"

        if po_line is None:
            label = item.item_code or item.description or f"line {item.line_number}"
            result.findings.append(Finding(
                check_source=CheckSource.BUSINESS, rule_code="line_not_on_po", field_name="item_code", line_number=item.line_number,
                severity=Severity.HIGH, invoice_value=label, erp_value="not on PO",
                message=f"Invoice line {item.line_number} ({label}) does not match any line on PO {po['po_number']}.",
            ))
            continue
        if po_line["line_number"] in used:
            result.findings.append(Finding(
                check_source=CheckSource.BUSINESS, rule_code="duplicate_line", field_name="item_code", line_number=item.line_number,
                severity=Severity.HIGH, invoice_value=item.item_code or item.description, erp_value=po_line["item_code"],
                message=f"Invoice line {item.line_number} bills PO line {po_line['line_number']} a second time.",
            ))
            continue
        used.add(po_line["line_number"])
        matched_codes.append(po_line["item_code"])
        if method != "item code":
            result.notes.append(f"Line {item.line_number} matched PO item {po_line['item_code']} by {method}.")
        _compare_line_values(item, po_line, rules, result)

    unbilled = [line["item_code"] for line in po_lines if line["line_number"] not in used]
    if unbilled:
        result.notes.append(f"PO lines not invoiced (partial delivery?): {', '.join(unbilled)}.")
    return matched_codes


def _compare_line_values(item: LineItem, po_line: dict[str, Any], rules: Rules, result: BusinessValidationResult) -> None:
    tolerances = rules.erp_tolerances
    po_quantity, po_price = Decimal(str(po_line["quantity"])), Decimal(str(po_line["unit_price"]))

    if item.quantity is not None:
        deviation = deviation_pct(item.quantity, po_quantity)
        if deviation > tolerances.quantity_pct:
            over_billed = item.quantity > po_quantity
            result.findings.append(Finding(
                check_source=CheckSource.BUSINESS, rule_code="quantity_mismatch", field_name="quantity", line_number=item.line_number,
                severity=Severity.HIGH if over_billed else Severity.MEDIUM,
                invoice_value=f"{item.quantity.normalize():f}", erp_value=f"{po_quantity.normalize():f}", deviation_pct=deviation,
                message=(f"Line {item.line_number} ({po_line['item_code']}): invoiced quantity {item.quantity.normalize():f} "
                         f"{'exceeds' if over_billed else 'is below'} PO quantity {po_quantity.normalize():f}."),
            ))

    if item.unit_price is not None:
        deviation = deviation_pct(item.unit_price, po_price)
        if deviation > tolerances.unit_price_pct:
            severe = deviation > tolerances.high_severity_price_deviation_pct
            result.findings.append(Finding(
                check_source=CheckSource.BUSINESS, rule_code="unit_price_mismatch", field_name="unit_price", line_number=item.line_number,
                severity=Severity.HIGH if severe else Severity.MEDIUM,
                invoice_value=f"{item.unit_price.normalize():f}", erp_value=f"{po_price.normalize():f}", deviation_pct=deviation,
                message=(f"Line {item.line_number} ({po_line['item_code']}): unit price {item.unit_price.normalize():f} deviates "
                         f"{deviation:.2f}% from PO price {po_price.normalize():f} (tolerance {tolerances.unit_price_pct}%)."),
            ))


def _compare_tax_rate(invoice: ParsedInvoice, matched_codes: list[str], rules: Rules, erp: ErpClient, result: BusinessValidationResult) -> None:
    invoice_rate = invoice.tax_rate_pct
    if invoice_rate is None and invoice.tax_amount is not None and invoice.subtotal_amount:
        invoice_rate = (invoice.tax_amount / invoice.subtotal_amount * 100).quantize(Decimal("0.01"))
    if invoice_rate is None or not matched_codes:
        return

    skus = {}
    for code in dict.fromkeys(matched_codes):
        sku = erp.sku(code)
        if sku is None:
            result.findings.append(Finding(
                check_source=CheckSource.BUSINESS, rule_code="unknown_sku", field_name="item_code", severity=Severity.HIGH,
                invoice_value=code, erp_value="not found", message=f"SKU {code} is not in the SKU master.",
            ))
            continue
        skus[code] = sku
    result.erp_snapshot["skus"] = skus

    expected_rates = {Decimal(str(sku["tax_rate_pct"])) for sku in skus.values()}
    if len(expected_rates) != 1:
        if expected_rates:
            result.notes.append("Matched SKUs carry different tax rates; invoice-level tax rate not compared.")
        return
    expected = expected_rates.pop()
    deviation = deviation_pct(invoice_rate, expected)
    if deviation > rules.erp_tolerances.tax_rate_pct:
        result.findings.append(Finding(
            check_source=CheckSource.BUSINESS, rule_code="tax_rate_mismatch", field_name="tax_rate_pct", severity=Severity.MEDIUM,
            invoice_value=f"{invoice_rate.normalize():f}", erp_value=f"{expected.normalize():f}", deviation_pct=deviation,
            message=f"Invoice tax rate {invoice_rate.normalize():f}% differs from the SKU master rate {expected.normalize():f}%.",
        ))


# ============================================================================
# Human corrections: validation of submitted values and overlaying them on
# the extracted invoice. Overlaying happens in memory for each validation run;
# the extracted values in the database are never changed.
# ============================================================================

_LINE_FIELD = re.compile(r"^line_items\[(\d+)\]\.(item_code|description|quantity|unit_price|line_total)$")
_TEXT_FIELDS = {"invoice_number", "vendor_name", "po_number"}
_DECIMAL_FIELDS = {"subtotal_amount", "tax_rate_pct", "tax_amount", "total_amount"}


class InvalidCorrectionError(ValueError):
    pass


def normalise_correction(field_name: str, value: str) -> str:
    """Validates a corrected value and returns its canonical text form."""
    value = value.strip()
    if not value:
        raise InvalidCorrectionError("Corrected value must not be empty.")
    if field_name in _TEXT_FIELDS:
        return value
    if field_name == "currency":
        if not re.fullmatch(r"[A-Za-z]{3}", value):
            raise InvalidCorrectionError("Currency must be a three-letter ISO code, for example EUR.")
        return value.upper()
    if field_name == "invoice_date":
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise InvalidCorrectionError("Date must be in YYYY-MM-DD format.") from exc
    line_match = _LINE_FIELD.match(field_name)
    if field_name in _DECIMAL_FIELDS or (line_match and line_match.group(2) in {"quantity", "unit_price", "line_total"}):
        try:
            return f"{Decimal(value.replace(',', ''))}"
        except InvalidOperation as exc:
            raise InvalidCorrectionError(f"{field_name} must be a number.") from exc
    if line_match:
        return value
    raise InvalidCorrectionError(f"'{field_name}' cannot be corrected.")


def current_value(invoice: ParsedInvoice, field_name: str) -> Any:
    if line_match := _LINE_FIELD.match(field_name):
        number, attribute = int(line_match.group(1)), line_match.group(2)
        item = next((line for line in invoice.line_items if line.line_number == number), None)
        return getattr(item, attribute) if item else None
    return getattr(invoice, field_name, None)


def apply_corrections(invoice: ParsedInvoice, corrections: list[dict[str, Any]]) -> tuple[ParsedInvoice, list[dict[str, Any]]]:
    """Returns a copy of the invoice with the latest correction for each field applied."""
    corrected = invoice.model_copy(deep=True)
    latest: dict[str, dict[str, Any]] = {}
    for correction in corrections:  # ordered oldest first, so later ones win
        latest[correction["field_name"]] = correction

    for field_name, correction in latest.items():
        value = correction["corrected_value"]
        if line_match := _LINE_FIELD.match(field_name):
            number, attribute = int(line_match.group(1)), line_match.group(2)
            item = next((line for line in corrected.line_items if line.line_number == number), None)
            if item is None:
                item = LineItem(line_number=number)
                corrected.line_items.append(item)
                corrected.line_items.sort(key=lambda line: line.line_number)
            setattr(item, attribute, Decimal(value) if attribute in {"quantity", "unit_price", "line_total"} else value)
        elif field_name == "invoice_date":
            corrected.invoice_date = date.fromisoformat(value)
        elif field_name in _DECIMAL_FIELDS:
            setattr(corrected, field_name, Decimal(value))
        else:
            setattr(corrected, field_name, value)

    applied = [
        {key: (str(val) if key == "corrected_at" else val) for key, val in correction.items()
         if key in {"field_name", "original_value", "corrected_value", "corrected_by", "corrected_at"}}
        for correction in latest.values()
    ]
    return corrected, applied
