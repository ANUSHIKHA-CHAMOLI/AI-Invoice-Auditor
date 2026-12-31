"""Extractor Agent: file text extraction (PDF, DOCX, images) and structured field parsing.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ElementTree
import zipfile
import pymupdf
import pytesseract
import re
from dataclasses import dataclass
from pathlib import Path
from PIL import Image, ImageOps
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from database import LineItem, ParsedInvoice


# ============================================================================
# Extractor Agent: turns an invoice file into raw text.
#
# PDFs are read through their embedded text layer first (PyMuPDF); only when a
# PDF has no usable text layer are its pages rendered (PyMuPDF) and OCR'd
# (Tesseract). DOCX files are read with the standard library (a DOCX is a ZIP of
# XML parts), keeping table rows as pipe-separated lines.
# ============================================================================

logger = logging.getLogger(__name__)

PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SUPPORTED_SUFFIXES = PDF_SUFFIXES | DOCX_SUFFIXES | IMAGE_SUFFIXES

# A PDF with fewer meaningful characters than this is treated as a scan.
MIN_TEXT_LAYER_CHARS = 25
OCR_RENDER_DPI = 300
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class UnsupportedFileError(ValueError):
    pass


class ExtractionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExtractedText:
    text: str
    method: str  # pymupdf | docx | tesseract
    ocr_confidence: float | None = None
    page_count: int = 1


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES


def extract_text(path: Path, ocr_languages: str) -> ExtractedText:
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        result = _extract_pdf(path, ocr_languages)
    elif suffix in DOCX_SUFFIXES:
        result = ExtractedText(text=_extract_docx(path), method="docx")
    elif suffix in IMAGE_SUFFIXES:
        try:
            with Image.open(path) as image:
                text, confidence = _ocr_image(image, ocr_languages)
        except (OSError, Image.UnidentifiedImageError) as exc:
            raise ExtractionError(f"Could not open image: {exc}") from exc
        result = ExtractedText(text=text, method="tesseract", ocr_confidence=confidence)
    else:
        raise UnsupportedFileError(f"Unsupported file type: {suffix or '(none)'}")

    if not result.text.strip():
        raise ExtractionError("No text could be extracted from the file")
    return result


def _extract_pdf(path: Path, ocr_languages: str) -> ExtractedText:
    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise ExtractionError(f"Could not open PDF: {exc}") from exc
    with document:
        pages = [page.get_text("text", sort=True) for page in document]  # reading order, row by row
        meaningful = sum(1 for char in "".join(pages) if char.isalnum())
        if meaningful >= MIN_TEXT_LAYER_CHARS:
            return ExtractedText(text="\n\n".join(pages).strip(), method="pymupdf", page_count=len(pages))

        logger.info("%s has no usable text layer; falling back to OCR", path.name)
        texts, confidences = [], []
        for page in document:
            pixmap = page.get_pixmap(dpi=OCR_RENDER_DPI)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            text, confidence = _ocr_image(image, ocr_languages)
            texts.append(text)
            if confidence is not None:
                confidences.append(confidence)
    mean_confidence = round(sum(confidences) / len(confidences), 2) if confidences else None
    return ExtractedText(text="\n\n".join(texts).strip(), method="tesseract", ocr_confidence=mean_confidence, page_count=len(texts))


def _ocr_image(image: Image.Image, languages: str) -> tuple[str, float | None]:
    prepared = ImageOps.grayscale(ImageOps.exif_transpose(image))
    try:
        text = pytesseract.image_to_string(prepared, lang=languages)
        data = pytesseract.image_to_data(prepared, lang=languages, output_type=pytesseract.Output.DICT)
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as exc:
        raise ExtractionError(f"Tesseract failed: {exc}") from exc
    word_confidences = [
        float(conf) for conf, word in zip(data["conf"], data["text"], strict=False) if word.strip() and float(conf) >= 0
    ]
    confidence = round(sum(word_confidences) / len(word_confidences), 2) if word_confidences else None
    return text, confidence


def _paragraph_text(paragraph: ElementTree.Element) -> str:
    parts = []
    for node in paragraph.iter():
        if node.tag == f"{_W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_W}tab":
            parts.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    return "".join(parts)


def _extract_docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise ExtractionError(f"Could not open DOCX: {exc}") from exc

    body = root.find(f"{_W}body")
    if body is None:
        return ""
    lines: list[str] = []
    for block in body:
        if block.tag == f"{_W}p":
            lines.append(_paragraph_text(block))
        elif block.tag == f"{_W}tbl":
            for row in block.iter(f"{_W}tr"):
                cells = [" ".join(_paragraph_text(p) for p in cell.iter(f"{_W}p")).strip() for cell in row.iter(f"{_W}tc")]
                lines.append(" | ".join(cells))
    return "\n".join(lines).strip()


# ============================================================================
# Turns extracted invoice text into structured fields.
#
# Parsing is deterministic and multilingual (English, German, Spanish labels),
# so the same text always yields the same values and every value can be traced
# back to the line it came from. It runs on the original text, not on the
# translation, so a translation mistake can never change an amount.
# ============================================================================

# --------------------------------------------------------------------- numbers
_NUMBER_TOKEN = re.compile(r"-?\d[\d.,]*")


def parse_number(text: str | None, *, language: str | None = None) -> Decimal | None:
    """Parses '1,617.00', '1.617,00', '25.00€', '$1.25', '40000' into a Decimal."""
    if text is None:
        return None
    match = _NUMBER_TOKEN.search(text.replace(" ", "").replace(" ", ""))
    if not match:
        return None
    token = match.group(0).rstrip(".,")
    negative = token.startswith("-")
    token = token.lstrip("-")

    if "," in token and "." in token:
        decimal_sep = "," if token.rfind(",") > token.rfind(".") else "."
        thousands_sep = "." if decimal_sep == "," else ","
        token = token.replace(thousands_sep, "").replace(decimal_sep, ".")
    elif "," in token:
        token = token.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", token) else token.replace(",", ".")
    elif token.count(".") > 1:
        token = token.replace(".", "")
    elif "." in token and language in {"de", "es", "it", "fr", "nl", "pt"} and re.fullmatch(r"\d{1,3}\.\d{3}", token):
        token = token.replace(".", "")  # '1.000' is one thousand in these locales

    try:
        value = Decimal(token)
    except InvalidOperation:
        return None
    return -value if negative else value


def _last_amount(line: str, *, language: str | None) -> Decimal | None:
    """Returns the last number on a line that is not a percentage."""
    candidates = [m for m in _NUMBER_TOKEN.finditer(line) if not line[m.end():].lstrip().startswith("%")]
    return parse_number(candidates[-1].group(0), language=language) if candidates else None


# ----------------------------------------------------------------------- dates
_MONTHS = {
    # English
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
    # German
    "januar": 1, "jänner": 1, "februar": 2, "märz": 3, "maerz": 3, "mai": 5, "juni": 6, "juli": 7,
    "oktober": 10, "okt": 10, "dezember": 12, "dez": 12,
    # Spanish
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
    "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DATE_NUMERIC = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b")
_DATE_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})\.?(?:\s+de)?[\s-]+({_MONTH_NAMES})\.?(?:\s+de)?[\s,-]+(\d{{4}})\b", re.IGNORECASE)
_DATE_MONTH_DAY = re.compile(rf"\b({_MONTH_NAMES})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.IGNORECASE)


def parse_date(text: str | None, formats: tuple[str, ...] = ()) -> date | None:
    """Tries the configured strptime formats (rules.yml > date_validation) first, then
    multilingual day-month-year patterns."""
    if not text:
        return None
    candidate = text.strip().rstrip(".,;")
    for fmt in formats:
        try:
            return datetime.strptime(candidate, fmt).date()
        except ValueError:
            continue
    try:
        if m := _DATE_ISO.search(text):
            return date(int(m[1]), int(m[2]), int(m[3]))
        if m := _DATE_DAY_MONTH.search(text):
            return date(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))
        if m := _DATE_MONTH_DAY.search(text):
            return date(int(m[3]), _MONTHS[m[1].lower()], int(m[2]))
        if m := _DATE_NUMERIC.search(text):
            first, second, year = int(m[1]), int(m[2]), int(m[3])
            # Day-first unless that is impossible (international invoices).
            return date(year, second, first) if second <= 12 else date(year, first, second)
    except ValueError:
        return None
    return None


# ---------------------------------------------------------------- header labels
_SEP = r"\s*[:#]\s*"
_INVOICE_NUMBER_LABELS = re.compile(
    r"(?:invoice\s*(?:no|number|nr|#)\.?|\binv\.?\s*(?:no|number|nr)\.?|rechnungs?\s*(?:nummer|nr)\.?|"
    r"factura\s*(?:no|n[º°o]|núm(?:ero)?)\.?|n[úu]mero\s+de\s+factura)" + _SEP + r"(?P<value>[A-Z0-9][A-Z0-9/_\-.]{2,})",
    re.IGNORECASE,
)
_PO_LABELS = re.compile(
    r"(?:\bpo\b\s*(?:reference|ref|no|number|nr)?\.?|purchase\s+order(?:\s*(?:no|number))?|"
    r"bestell(?:nummer|nr)\.?|referencia\s+de\s+pedido|n[úu]mero\s+de\s+pedido|pedido)" + _SEP + r"(?P<value>[A-Z0-9][A-Z0-9/_\-]{2,})",
    re.IGNORECASE,
)
_DATE_LABELS = re.compile(
    r"(?:invoice\s+date|rechnungsdatum|fecha\s+de\s+factura|fecha|datum|\bdate)" + _SEP + r"(?P<value>.+)",
    re.IGNORECASE,
)
_VENDOR_LABELS = re.compile(r"^\s*(?:vendor|supplier|from|lieferant|proveedor)" + _SEP + r"(?P<value>.+)$", re.IGNORECASE)
_CURRENCY_LABEL = re.compile(r"(?:currency|währung|moneda)" + _SEP + r"(?P<value>[A-Z]{3})\b", re.IGNORECASE)

_PO_FALLBACK = re.compile(r"\bPO[-\s]?\d{3,}\b")
_INVOICE_FALLBACK = re.compile(r"\bINV[-\s]?[A-Z0-9]{3,}\b")
_KNOWN_ISO_CURRENCIES = {"USD", "EUR", "GBP", "INR", "VND", "JPY", "CNY", "AUD", "CAD", "CHF", "SGD", "AED", "MXN", "BRL"}
_ISO_TOKEN = re.compile(r"\b([A-Z]{3})\b")
_NON_VENDOR_FIRST_LINES = re.compile(r"^(invoice|factura|rechnung|debit note|credit note|tax invoice|bill)\b", re.IGNORECASE)

# ---------------------------------------------------------------- amount lines
_SUBTOTAL_LINE = re.compile(
    r"^\s*(?:sub\s*-?\s*total|zwischensumme|nettobetrag|netto|base\s+imponible|total\s+excluding\s+tax|"
    r"total\s+excl\.?\s*(?:tax|vat)|net\s+amount)(?![a-z])",
    re.IGNORECASE,
)
_TAX_LINE = re.compile(r"^\s*(?:total\s+vat|total\s+tax|sales\s+tax|tax|vat|gst|mwst|ust|iva)(?![a-z])", re.IGNORECASE)
_TOTAL_LINE = re.compile(
    r"^\s*(?:total\s+amount\s+due|amount\s+due|grand\s+total|total\s+including\s+tax|total\s+incl\.?|"
    r"gesamtbetrag|gesamtsumme|importe\s+total|total\s+a\s+pagar|total)(?![a-z])",
    re.IGNORECASE,
)
_RATE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_ITEM_CODE = re.compile(r"^[A-Z]{2,}[-_]?\d+[A-Z0-9\-]*$")

_WHITESPACE_ROW = re.compile(
    r"^\s*(?:(?P<code>[A-Z]{2,}[-_]?\d+[A-Z0-9\-]*)\s+)?"
    r"(?P<desc>[^\W\d_][^|]*?)\s+"
    r"(?P<qty>\d[\d.,]*)\s+[^\d\s]?(?P<price>\d[\d.,]*)[^\d\s]?\s+[^\d\s]?(?P<total>\d[\d.,]*)[^\d\s]?\s*$"
)
_KV_DESCRIPTION = re.compile(r"^\s*(?:description|beschreibung|descripci[oó]n|item)" + _SEP + r"(?P<value>.+)$", re.IGNORECASE)
_KV_QUANTITY = re.compile(r"^\s*(?:quantity|qty|menge|cantidad)" + _SEP + r"(?P<value>.+)$", re.IGNORECASE)
_KV_UNIT_PRICE = re.compile(r"^\s*(?:unit\s+price|price|preis|einzelpreis|precio(?:\s+unitario)?)" + _SEP + r"(?P<value>.+)$", re.IGNORECASE)
_KV_ITEM_CODE = re.compile(r"^\s*(?:item\s+code|sku|artikel(?:code|nummer)|c[oó]digo)" + _SEP + r"(?P<value>\S+)", re.IGNORECASE)


class InvoiceParser:
    def __init__(self, currency_symbols: dict[str, str], date_formats: list[str] | tuple[str, ...] = ()) -> None:
        self._currency_symbols = currency_symbols
        self._date_formats = tuple(date_formats)

    def parse(self, text: str, *, language: str | None = None) -> ParsedInvoice:
        lines = [line.rstrip() for line in text.splitlines()]
        sources: dict[str, str] = {}
        notes: list[str] = []

        invoice = ParsedInvoice()
        invoice.invoice_number = self._labelled(lines, _INVOICE_NUMBER_LABELS, sources, "invoice_number")
        if invoice.invoice_number is None and (m := _INVOICE_FALLBACK.search(text)):
            invoice.invoice_number = m.group(0).replace(" ", "-")
            sources["invoice_number"] = "pattern match (no label)"

        invoice.po_number = self._labelled(lines, _PO_LABELS, sources, "po_number")
        if invoice.po_number is None and (m := _PO_FALLBACK.search(text)):
            invoice.po_number = m.group(0).replace(" ", "-")
            sources["po_number"] = "pattern match (no label)"

        for line in lines:
            if m := _DATE_LABELS.search(line):
                parsed = parse_date(m.group("value"), self._date_formats)
                if parsed:
                    invoice.invoice_date = parsed
                    sources["invoice_date"] = line.strip()
                    break

        invoice.vendor_name = self._vendor(lines, sources)
        self._amounts(lines, invoice, sources, language)
        invoice.currency = self._currency(text, lines, sources)
        invoice.line_items, strategy = self._line_items(lines, language)
        if strategy:
            sources["line_items"] = strategy
        else:
            notes.append("No line items could be identified in the document.")

        invoice.extras = {"field_sources": sources, "parse_notes": notes}
        return invoice

    # ----------------------------------------------------------------- header
    @staticmethod
    def _labelled(lines: list[str], pattern: re.Pattern[str], sources: dict[str, str], field: str) -> str | None:
        for line in lines:
            if m := pattern.search(line):
                sources[field] = line.strip()
                return m.group("value").strip().rstrip(".,;")
        return None

    @staticmethod
    def _vendor(lines: list[str], sources: dict[str, str]) -> str | None:
        for line in lines:
            if m := _VENDOR_LABELS.match(line):
                sources["vendor_name"] = line.strip()
                return m.group("value").strip()
        for line in lines:
            candidate = line.strip()
            if not candidate or not any(char.isalpha() for char in candidate):
                continue
            if _NON_VENDOR_FIRST_LINES.match(candidate):
                continue
            sources["vendor_name"] = "first line of the document"
            return candidate
        return None

    def _amounts(self, lines: list[str], invoice: ParsedInvoice, sources: dict[str, str], language: str | None) -> None:
        for line in lines:
            if _SUBTOTAL_LINE.match(line):
                field = "subtotal_amount"
            elif _TAX_LINE.match(line):
                field = "tax_amount"
                if rate := _RATE.search(line):
                    invoice.tax_rate_pct = parse_number(rate.group(1), language=language)
            elif _TOTAL_LINE.match(line):
                field = "total_amount"
            else:
                continue
            amount = _last_amount(line, language=language)
            if amount is not None:
                setattr(invoice, field, amount)  # the last occurrence wins: grand totals come last
                sources[field] = line.strip()

    def _currency(self, text: str, lines: list[str], sources: dict[str, str]) -> str | None:
        if m := _CURRENCY_LABEL.search(text):
            sources["currency"] = "currency label"
            return m.group("value").upper()

        def currencies_in(fragment: str) -> list[str]:
            found = [code for symbol, code in self._currency_symbols.items() if symbol in fragment]
            found += [code for code in _ISO_TOKEN.findall(fragment) if code in _KNOWN_ISO_CURRENCIES]
            return found

        for line in reversed(lines):
            if _TOTAL_LINE.match(line) and len(found := set(currencies_in(line))) == 1:
                sources["currency"] = line.strip()
                return found.pop()

        counts: Counter[str] = Counter()
        for symbol, code in self._currency_symbols.items():
            counts[code] += text.count(symbol)
        for code in _ISO_TOKEN.findall(text):
            if code in _KNOWN_ISO_CURRENCIES:
                counts[code] += 1
        ranked = [item for item in counts.most_common() if item[1] > 0]
        if not ranked:
            return None
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            sources["currency"] = "ambiguous: " + ", ".join(code for code, _ in ranked)
            return None
        sources["currency"] = "most frequent currency in the document"
        return ranked[0][0]

    # ------------------------------------------------------------- line items
    def _line_items(self, lines: list[str], language: str | None) -> tuple[list[LineItem], str | None]:
        items = self._pipe_table(lines, language)
        if items:
            return items, "pipe-separated table"
        items = self._whitespace_table(lines, language)
        if items:
            return items, "whitespace table (rows where quantity x price = total)"
        items = self._key_value_item(lines, language)
        if items:
            return items, "labelled single item"
        return [], None

    @staticmethod
    def _pipe_table(lines: list[str], language: str | None) -> list[LineItem]:
        items: list[LineItem] = []
        for line in lines:
            if line.count("|") < 3:
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 4 or not any(char.isdigit() for char in cells[-1]):
                continue  # header or decoration row
            quantity = parse_number(cells[-3], language=language)
            unit_price = parse_number(cells[-2], language=language)
            line_total = parse_number(cells[-1], language=language)
            if quantity is None and unit_price is None:
                continue
            leading = [cell for cell in cells[:-3] if cell]
            code: str | None = None
            description: str | None = None
            if len(leading) >= 2:
                code, description = leading[0], " ".join(leading[1:])
            elif len(leading) == 1:
                if _ITEM_CODE.match(leading[0]):
                    code = leading[0]
                else:
                    description = leading[0]
            items.append(LineItem(
                line_number=len(items) + 1, item_code=code, description=description,
                quantity=quantity, unit_price=unit_price, line_total=line_total,
            ))
        return items

    @staticmethod
    def _whitespace_table(lines: list[str], language: str | None) -> list[LineItem]:
        items: list[LineItem] = []
        for line in lines:
            if _SUBTOTAL_LINE.match(line) or _TOTAL_LINE.match(line) or _TAX_LINE.match(line):
                if items:
                    break
                continue
            m = _WHITESPACE_ROW.match(line)
            if not m:
                continue
            quantity = parse_number(m["qty"], language=language)
            unit_price = parse_number(m["price"], language=language)
            line_total = parse_number(m["total"], language=language)
            if None in (quantity, unit_price, line_total) or line_total == 0:
                continue
            # Without column separators, only trust rows whose arithmetic is self-consistent.
            if abs(quantity * unit_price - line_total) > abs(line_total) * Decimal("0.02"):
                continue
            items.append(LineItem(
                line_number=len(items) + 1, item_code=m["code"], description=m["desc"].strip(),
                quantity=quantity, unit_price=unit_price, line_total=line_total,
            ))
        return items

    @staticmethod
    def _key_value_item(lines: list[str], language: str | None) -> list[LineItem]:
        values: dict[str, str] = {}
        for line in lines:
            for key, pattern in (("description", _KV_DESCRIPTION), ("quantity", _KV_QUANTITY),
                                 ("unit_price", _KV_UNIT_PRICE), ("item_code", _KV_ITEM_CODE)):
                if key not in values and (m := pattern.match(line)):
                    values[key] = m.group("value").strip()
        if "description" not in values and "quantity" not in values:
            return []
        return [LineItem(
            line_number=1,
            item_code=values.get("item_code"),
            description=values.get("description"),
            quantity=parse_number(values.get("quantity"), language=language),
            unit_price=parse_number(values.get("unit_price"), language=language),
        )]
