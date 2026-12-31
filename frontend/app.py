"""Invoice audit dashboard (human-in-the-loop). Run with: streamlit run app.py

One file, in four parts: look and feel, read-only database access (audit schema),
calls to the agent API (every change goes through the agent), and the four pages.
"""

from __future__ import annotations

import html
import json
import math
import os
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx
import pandas as pd
import psycopg
import streamlit as st
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row


# ============================================================================
# Visual language shared by every page: tokens, CSS and small render helpers.
# ============================================================================

TRANSLATION_LABELS = {"not_required": "no translation needed", "translated": "translated", "unavailable": "not translated (no model configured)", "failed": "translation failed"}
DECISION_LABELS = {"approve": "Approve", "review": "Manual review", "reject": "Reject"}
SEVERITY_LABELS = {"high": "High", "medium": "Medium", "low": "Low"}

_CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap");
:root {
  --paper: #FAFAF8; --ink: #1E2933; --muted: #5D6873; --rule: #DDE2E6; --wash: #F0F2F4;
  --action: #1F4E79; --approve: #2E6A4E; --review: #94650A; --reject: #A3322C;
  --approve-wash: #E8F1EC; --review-wash: #F7EFDD; --reject-wash: #F6E4E2;
}
html, body, p, li, label, input, textarea, select, button, td, th, h1, h2, h3, h4,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {
  font-family: "IBM Plex Sans", -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.block-container { max-width: 1180px; padding-top: 2.2rem; }
h1 { font-size: 1.65rem !important; font-weight: 600 !important; letter-spacing: -0.01em; }
h2 { font-size: 1.15rem !important; font-weight: 600 !important; }
h3 { font-size: 1rem !important; font-weight: 600 !important; }
[data-testid="stSidebar"] { background: var(--wash); border-right: 1px solid var(--rule); }
[data-testid="stDataFrame"] { font-variant-numeric: tabular-nums; }

.lede { color: var(--muted); margin: -0.4rem 0 1.4rem; max-width: 70ch; }
.counts { display: flex; gap: 2.4rem; margin: 0 0 1.6rem; flex-wrap: wrap; }
.counts div { min-width: 7rem; }
.counts .n { font-size: 1.5rem; font-weight: 600; font-variant-numeric: tabular-nums; display: block; line-height: 1.2; }
.counts .l { color: var(--muted); font-size: 0.86rem; }
.counts .approve .n { color: var(--approve); } .counts .review .n { color: var(--review); } .counts .reject .n { color: var(--reject); }

.decision { display: inline-block; padding: 0.18rem 0.6rem; border-radius: 3px; font-weight: 600; font-size: 0.92rem; border: 1.5px solid currentColor; }
.decision.approve { color: var(--approve); background: var(--approve-wash); }
.decision.review  { color: var(--review);  background: var(--review-wash); }
.decision.reject  { color: var(--reject);  background: var(--reject-wash); }
.invoice-head { display: flex; align-items: center; gap: 1rem; flex-wrap: wrap; margin-bottom: 0.2rem; }
.invoice-head h1 { margin: 0; padding: 0; }
.meta { color: var(--muted); margin-bottom: 1.2rem; }
.summary { border-left: 3px solid var(--rule); padding: 0.2rem 0 0.2rem 0.9rem; max-width: 78ch; margin-bottom: 1.4rem; }

table.facts { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; border: none; }
[data-testid="stMarkdownContainer"] table.facts th, [data-testid="stMarkdownContainer"] table.facts td {
  text-align: left; padding: 0.45rem 0.75rem; border: none; border-bottom: 1px solid var(--rule); vertical-align: top; }
table.facts th { color: var(--muted); font-weight: 500; font-size: 0.86rem; }
[data-testid="stMarkdownContainer"] table.facts td.num, [data-testid="stMarkdownContainer"] table.facts th.num { text-align: right; }
table.facts td.off { color: var(--reject); font-weight: 600; background: var(--reject-wash); }
table.facts td.ok { color: var(--muted); }
table.facts tr.unmatched td { color: var(--reject); }
.sev { font-weight: 600; font-size: 0.86rem; }
.sev.high { color: var(--reject); } .sev.medium { color: var(--review); } .sev.low { color: var(--muted); }
.quiet { color: var(--muted); font-size: 0.9rem; }
.source { border-top: 1px solid var(--rule); padding: 0.6rem 0; font-size: 0.9rem; }
.source b { font-weight: 600; }
</style>
"""


def apply_style() -> None:
    # Sent as one HTML block: Markdown would end the block at a blank line, so there are none.
    # The font falls back to the system sans-serif when the machine has no internet access.
    st.markdown("\n".join(line for line in _CSS.splitlines() if line.strip()), unsafe_allow_html=True)


def esc(value: Any) -> str:
    return "" if value is None else html.escape(str(value))


def _blank(value: Any) -> bool:
    return value is None or value == "" or (isinstance(value, float) and math.isnan(value))


def money(value: Any, currency: str | None = None) -> str:
    if _blank(value):
        return "—"
    currency = None if _blank(currency) else currency
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return str(value)
    text = f"{amount:,.2f}"
    return f"{text} {currency}" if currency else text


def number(value: Any) -> str:
    if _blank(value):
        return "—"
    try:
        return f"{Decimal(str(value)).normalize():f}"
    except InvalidOperation:
        return str(value)


def date_text(value: Any) -> str:
    if _blank(value):
        return "unknown"
    try:
        return date.fromisoformat(str(value)[:10]).strftime("%d %b %Y").lstrip("0")
    except ValueError:
        return str(value)


def decision_badge(recommendation: str | None) -> str:
    if not recommendation:
        return '<span class="quiet">Not validated</span>'
    return f'<span class="decision {esc(recommendation)}">{DECISION_LABELS.get(recommendation, recommendation)}</span>'


def counts(items: list[tuple[str, int, str]]) -> None:
    cells = "".join(f'<div class="{css}"><span class="n">{n}</span><span class="l">{esc(label)}</span></div>' for label, n, css in items)
    st.markdown(f'<div class="counts">{cells}</div>', unsafe_allow_html=True)


def lede(text: str) -> None:
    st.markdown(f'<p class="lede">{esc(text)}</p>', unsafe_allow_html=True)


# ============================================================================
# Read-only access to the audit schema (role ui_svc can only SELECT from audit).
# ============================================================================

REFRESH_SECONDS = 5


def _conninfo() -> str:
    missing = [name for name in ("UI_DB_HOST", "UI_DB_NAME", "UI_DB_USER", "UI_DB_PASSWORD") if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
    return make_conninfo(
        host=os.environ["UI_DB_HOST"], port=os.getenv("UI_DB_PORT", "5432"), dbname=os.environ["UI_DB_NAME"],
        user=os.environ["UI_DB_USER"], password=os.environ["UI_DB_PASSWORD"], connect_timeout=5,
        application_name="invoice-dashboard", options="-c default_transaction_read_only=on",
    )


def _rows(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with psycopg.connect(_conninfo(), row_factory=dict_row) as conn:
        return conn.execute(sql, params).fetchall()


def db_check_database() -> None:
    _rows("SELECT 1")


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def db_invoices() -> pd.DataFrame:
    rows = _rows(
        "SELECT invoice_id::text, invoice_number, vendor_name, invoice_date, total_amount, currency, recommendation, "
        "validation_status, discrepancy_count, missing_field_count, correction_count, source_language, file_name, "
        "last_validated_at FROM audit.invoice_overview WHERE latest_run_number IS NOT NULL "
        "ORDER BY CASE recommendation WHEN 'reject' THEN 0 WHEN 'review' THEN 1 ELSE 2 END, last_validated_at DESC"
    )
    return pd.DataFrame(rows)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def db_invoice(invoice_id: str) -> dict[str, Any] | None:
    rows = _rows("SELECT * FROM audit.invoice_audit WHERE invoice_id = %s", (invoice_id,))
    return rows[0] if rows else None


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def db_runs(invoice_id: str) -> list[dict[str, Any]]:
    return _rows(
        "SELECT id, run_number, trigger, recommendation, validation_status, summary, summary_source, missing_fields, notes, "
        "report, created_at FROM audit.validation_runs WHERE invoice_id = %s ORDER BY run_number DESC", (invoice_id,),
    )


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def db_discrepancies(run_id: int) -> list[dict[str, Any]]:
    return _rows(
        "SELECT check_source, rule_code, field_name, line_number, invoice_value, erp_value, expected_value, deviation_pct, "
        "severity, message FROM audit.discrepancies WHERE run_id = %s "
        "ORDER BY CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, line_number NULLS FIRST", (run_id,),
    )


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def db_feedback(invoice_id: str) -> list[dict[str, Any]]:
    return _rows(
        "SELECT feedback_type, field_name, original_value, corrected_value, comment, corrected_by, corrected_at, revalidated "
        "FROM audit.human_feedback WHERE invoice_id = %s ORDER BY corrected_at DESC, id DESC", (invoice_id,),
    )


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def db_file_events(limit: int = 200) -> pd.DataFrame:
    return pd.DataFrame(_rows(
        "SELECT id, file_name, status, error_message, detected_at, finished_at, invoice_id::text "
        "FROM audit.file_events ORDER BY id DESC LIMIT %s", (limit,),
    ))


def db_clear_cache() -> None:
    st.cache_data.clear()


# ============================================================================
# HTTP client for the agent service. Every change goes through the agent;
# the dashboard itself never writes to the database.
# ============================================================================

AGENT_BASE_URL = os.getenv("AGENT_BASE_URL", "http://agent:8000").rstrip("/")


class AgentError(RuntimeError):
    pass


def _api_request(method: str, path: str, *, timeout: float = 30.0, **kwargs: Any) -> Any:
    try:
        response = httpx.request(method, f"{AGENT_BASE_URL}{path}", timeout=timeout, **kwargs)
    except httpx.HTTPError as exc:
        raise AgentError(f"The audit service is not reachable ({exc.__class__.__name__}).") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise AgentError(str(detail))
    return response.json() if "json" in response.headers.get("content-type", "") else response.text


def api_health() -> dict[str, Any]:
    try:
        response = httpx.get(f"{AGENT_BASE_URL}/health", timeout=5)
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise AgentError("The audit service is not reachable.") from exc


def api_upload(file_name: str, content: bytes) -> dict[str, Any]:
    return _api_request("POST", "/invoices/upload", files={"file": (file_name, content)})


def api_submit_correction(invoice_id: str, corrected_by: str, field_name: str, value: str, comment: str | None) -> dict[str, Any]:
    return _api_request("POST", f"/invoices/{invoice_id}/corrections", timeout=180, json={
        "corrected_by": corrected_by, "comment": comment or None, "revalidate": True,
        "corrections": [{"field_name": field_name, "corrected_value": value}],
    })


def api_add_note(invoice_id: str, corrected_by: str, comment: str) -> dict[str, Any]:
    return _api_request("POST", f"/invoices/{invoice_id}/notes", json={"corrected_by": corrected_by, "comment": comment})


def api_revalidate(invoice_id: str) -> dict[str, Any]:
    return _api_request("POST", f"/invoices/{invoice_id}/revalidate", timeout=180)


def api_retry_file(event_id: int) -> dict[str, Any]:
    return _api_request("POST", f"/files/{event_id}/retry", timeout=300)


def api_report_html(invoice_id: str) -> str:
    return _api_request("GET", f"/invoices/{invoice_id}/report.html")


def api_ask(question: str, invoice_id: str | None) -> dict[str, Any]:
    return _api_request("POST", "/query", timeout=300, json={"question": question, "invoice_id": invoice_id})


# ============================================================================
# Pages
# ============================================================================

PAGES: dict[str, Any] = {}  # filled in by main(); used to link between pages


def queue_page() -> None:
    """Review queue: every audited invoice, the ones needing attention first."""
    st.title("Review queue")
    lede("Invoices that need a decision are listed first. Select a row to see the evidence and act on it.")

    try:
        frame = db_invoices()
    except Exception as exc:
        st.error(f"Could not load invoices: {exc}")
        st.stop()

    if frame.empty:
        st.info("No invoices have been audited yet. Add files on the Intake page or drop them into the incoming folder.")
        st.page_link(PAGES["intake"], label="Go to Intake", icon=":material/upload_file:")
        st.stop()

    by_decision = frame["recommendation"].value_counts()
    counts([
        ("Rejected", int(by_decision.get("reject", 0)), "reject"),
        ("Manual review", int(by_decision.get("review", 0)), "review"),
        ("Approved", int(by_decision.get("approve", 0)), "approve"),
        ("Total audited", len(frame), ""),
    ])

    filter_col, search_col = st.columns([2, 3])
    choice = filter_col.segmented_control(
        "Show", options=["Needs attention", "All", "Approved"], default="Needs attention", label_visibility="collapsed",
    )
    search = search_col.text_input("Search", placeholder="Search by invoice number or vendor", label_visibility="collapsed")

    view = frame
    if choice == "Needs attention":
        view = view[view["recommendation"].isin(["reject", "review"])]
    elif choice == "Approved":
        view = view[view["recommendation"] == "approve"]
    if search:
        needle = search.strip().lower()
        view = view[view["invoice_number"].fillna("").str.lower().str.contains(needle, regex=False)
                    | view["vendor_name"].fillna("").str.lower().str.contains(needle, regex=False)]

    if view.empty:
        st.caption("No invoices match this view.")
        st.stop()

    table = view.assign(
        decision=view["recommendation"].map(DECISION_LABELS),
        invoice=view["invoice_number"].fillna("(no number)"),
        amount=[money(total, currency) for total, currency in zip(view["total_amount"], view["currency"])],
        issues=view["discrepancy_count"] + view["missing_field_count"],
    )[["decision", "invoice", "vendor_name", "invoice_date", "amount", "issues", "correction_count", "file_name"]]

    event = st.dataframe(
        table, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row",
        column_config={
            "decision": "Decision", "invoice": "Invoice", "vendor_name": "Vendor",
            "invoice_date": st.column_config.DateColumn("Invoice date", format="D MMM YYYY"),
            "amount": st.column_config.TextColumn("Total"),
            "issues": st.column_config.NumberColumn("Issues", help="Discrepancies plus missing fields in the latest run"),
            "correction_count": st.column_config.NumberColumn("Corrections"),
            "file_name": "File",
        },
    )
    if event.selection.rows:
        chosen = view.iloc[event.selection.rows[0]]["invoice_id"]
        st.session_state["invoice_id"] = chosen
        st.switch_page(PAGES["invoice"], query_params={"id": chosen})


def invoice_page() -> None:
    """One invoice: the decision, the evidence behind it, and the auditor's tools."""
    HEADER_FIELDS = {
        "invoice_number": "Invoice number", "invoice_date": "Invoice date (YYYY-MM-DD)", "vendor_name": "Vendor name",
        "po_number": "Purchase order number", "currency": "Currency (ISO code)", "subtotal_amount": "Subtotal",
        "tax_rate_pct": "Tax rate %", "tax_amount": "Tax amount", "total_amount": "Total amount",
    }
    LINE_FIELDS = {"item_code": "item code", "description": "description", "quantity": "quantity",
                   "unit_price": "unit price", "line_total": "line total"}
    _MATCH_NOTE = re.compile(r"Line (\d+) matched PO item (\S+?) by")

    try:
        frame = db_invoices()
    except Exception as exc:
        st.error(f"Could not load invoices: {exc}")
        st.stop()
    if frame.empty:
        st.title("Invoice")
        st.info("No invoices have been audited yet.")
        st.stop()

    ids = frame["invoice_id"].tolist()
    labels = {row.invoice_id: f"{row.invoice_number or '(no number)'}  —  {row.vendor_name or 'unknown vendor'}" for row in frame.itertuples()}
    selected = st.query_params.get("id") or st.session_state.get("invoice_id")
    invoice_id = st.selectbox("Invoice", ids, index=ids.index(selected) if selected in ids else 0,
                              format_func=labels.get, label_visibility="collapsed")
    st.session_state["invoice_id"] = invoice_id
    if st.query_params.get("id") != invoice_id:
        st.query_params["id"] = invoice_id  # the address bar always links to the invoice on screen

    record = db_invoice(invoice_id)
    history = db_runs(invoice_id)
    if record is None or not history:
        st.warning("This invoice has not finished processing yet.")
        st.stop()
    latest = history[0]
    report = latest["report"]
    shown = report["invoice"]  # the values validated in the latest run, corrections included
    currency = shown.get("currency")

    # ------------------------------------------------------------------ header
    st.markdown(
        f'<div class="invoice-head"><h1>{esc(shown.get("invoice_number") or "Invoice without number")}</h1>'
        f'{decision_badge(latest["recommendation"])}</div>'
        f'<div class="meta">{esc(shown.get("vendor_name") or "Unknown vendor")}, PO {esc(shown.get("po_number") or "not stated")}, '
        f'dated {esc(date_text(shown.get("invoice_date")))}, total {esc(money(shown.get("total_amount"), currency))}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="summary">{esc(latest["summary"])}</div>', unsafe_allow_html=True)

    checks_tab, compare_tab, correct_tab, text_tab, history_tab = st.tabs(
        ["Checks", "Invoice vs purchase order", "Correct and re-validate", "Document text", "History"]
    )


    # ------------------------------------------------------------------ checks
    def _reference(row: dict[str, Any]) -> str:
        if row["erp_value"]:
            return f"{esc(row['erp_value'])} <span class='quiet'>ERP</span>"
        if row["expected_value"]:
            return f"{esc(row['expected_value'])} <span class='quiet'>calculated</span>"
        return "—"


    def _deviation(row: dict[str, Any]) -> str:
        return "—" if row["deviation_pct"] is None else f"{float(row['deviation_pct']):.2f}%"


    with checks_tab:
        found = db_discrepancies(latest["id"])
        missing = latest["missing_fields"] or []
        if not found and not missing:
            st.success("Every completeness, arithmetic and ERP check passed in the latest run.")
        if found:
            st.subheader(f"Discrepancies ({len(found)})")
            rows = "".join(
                f"<tr><td class='sev {esc(r['severity'])}'>{SEVERITY_LABELS[r['severity']]}</td><td>{esc(r['message'])}</td>"
                f"<td>{esc(r['invoice_value'] or '—')}</td><td>{_reference(r)}</td>"
                f"<td class='num'>{_deviation(r)}</td></tr>"
                for r in found
            )
            st.markdown(
                "<table class='facts'><tr><th>Severity</th><th>What was found</th><th>Invoice</th><th>Reference</th>"
                f"<th class='num'>Deviation</th></tr>{rows}</table>", unsafe_allow_html=True,
            )
        if missing:
            st.subheader(f"Missing fields ({len(missing)})")
            st.markdown("\n".join(f"- `{name}`" for name in missing))
            st.caption("Fill these in on the “Correct and re-validate” tab if the document shows them.")
        if latest["notes"]:
            st.subheader("Notes")
            st.markdown("\n".join(f"- {note}" for note in latest["notes"]))
        language = report.get("language", {})
        st.caption(
            f"Read by {record['extraction_method']}"
            + (f" (OCR confidence {record['ocr_confidence']})" if record["ocr_confidence"] is not None else "")
            + f". Source language {language.get('source_language') or 'unknown'}, {TRANSLATION_LABELS.get(language.get('translation_status'), language.get('translation_status'))}"
            + (f", confidence {language['translation_confidence']:.2f}" if language.get("translation_confidence") is not None else "")
            + f". Summary written by {'the reasoning model' if latest['summary_source'] == 'llm' else 'rules'}."
        )


    # --------------------------------------------------------------- comparison
    def _po_line_for(item: dict[str, Any], po_lines: list[dict[str, Any]], notes: list[str]) -> dict[str, Any] | None:
        by_code = {line["item_code"].upper(): line for line in po_lines}
        if item.get("item_code"):
            return by_code.get(item["item_code"].upper())
        for note in notes:
            match = _MATCH_NOTE.search(note)
            if match and int(match.group(1)) == item["line_number"]:
                return by_code.get(match.group(2).upper())
        return None


    with compare_tab:
        erp = report.get("erp") or {}
        po = erp.get("purchase_order")
        if not po:
            st.info("No purchase order was found for this invoice, so there is nothing to compare against."
                    " Correct the PO number if the document shows a different one.")
        else:
            off_cells = {(d["line_number"], d["field_name"]) for d in db_discrepancies(latest["id"]) if d["check_source"] == "business"}
            vendor = erp.get("vendor") or {}
            st.markdown(
                "<table class='facts'><tr><th></th><th>Invoice</th><th>Purchase order " + esc(po["po_number"]) + "</th></tr>"
                f"<tr><th>Vendor</th><td class='{'off' if (None, 'vendor_name') in off_cells else ''}'>{esc(shown.get('vendor_name') or '—')}</td>"
                f"<td>{esc(vendor.get('vendor_name', '—'))} <span class='quiet'>{esc(po['vendor_id'])}</span></td></tr>"
                f"<tr><th>Currency</th><td class='{'off' if (None, 'currency') in off_cells else ''}'>{esc(currency or 'not stated')}</td>"
                f"<td>{esc(po['currency'])}</td></tr></table>", unsafe_allow_html=True,
            )
            st.write("")
            def cell(line_number: int, field: str, invoice_value: Any, po_value: Any) -> str:
                css = "off" if (line_number, field) in off_cells else ""
                render = money if field == "unit_price" else number
                return (f"<td class='num {css}'>{esc(render(invoice_value))}</td>"
                        f"<td class='num ok'>{esc(render(po_value))}</td>")

            rows = []
            for item in shown.get("line_items", []):
                po_line = _po_line_for(item, po["line_items"], latest["notes"] or [])
                if po_line is None:
                    rows.append(f"<tr class='unmatched'><td>{item['line_number']}</td><td>{esc(item.get('item_code') or '—')}</td>"
                                f"<td>{esc(item.get('description') or '—')}</td><td colspan='4'>Not on the purchase order</td></tr>")
                    continue
                rows.append(
                    f"<tr><td>{item['line_number']}</td><td>{esc(po_line['item_code'])}</td><td>{esc(item.get('description') or po_line['description'])}</td>"
                    + cell(item["line_number"], "quantity", item.get("quantity"), po_line["quantity"])
                    + cell(item["line_number"], "unit_price", item.get("unit_price"), po_line["unit_price"]) + "</tr>"
                )
            st.markdown(
                "<table class='facts'><tr><th>#</th><th>Item</th><th>Description</th><th class='num'>Qty invoiced</th>"
                "<th class='num'>Qty ordered</th><th class='num'>Price invoiced</th><th class='num'>Price ordered</th></tr>"
                + "".join(rows) + "</table>", unsafe_allow_html=True,
            )
            st.caption("Highlighted values are outside the tolerances in config/rules.yml. ERP data as returned by the ERP service at validation time.")


    # -------------------------------------------------------------- corrections
    with correct_tab:
        st.markdown("Corrections are recorded alongside the original extraction, which is never overwritten. "
                    "Saving a correction re-runs every check with the corrected value.")
        field_options = dict(HEADER_FIELDS)
        for item in shown.get("line_items", []):
            for key, label in LINE_FIELDS.items():
                field_options[f"line_items[{item['line_number']}].{key}"] = f"Line {item['line_number']} {label}"

        def current(field: str) -> Any:
            match = re.match(r"line_items\[(\d+)\]\.(\w+)", field)
            if match:
                item = next((i for i in shown.get("line_items", []) if i["line_number"] == int(match.group(1))), {})
                return item.get(match.group(2))
            return shown.get(field)

        with st.form("correction", clear_on_submit=False):
            auditor = st.text_input("Your name", value=st.session_state.get("auditor", ""), max_chars=128)
            field = st.selectbox("Field to correct", list(field_options), format_func=field_options.get)
            st.caption(f"Value used in the latest run: {current(field) if current(field) not in (None, '') else 'empty'}")
            value = st.text_input("Correct value")
            comment = st.text_area("Reason (optional)", height=80, placeholder="For example: confirmed with the vendor by email")
            submitted = st.form_submit_button("Save correction and re-validate", type="primary")
        if submitted:
            if not auditor.strip() or not value.strip():
                st.error("Enter your name and the correct value.")
            else:
                st.session_state["auditor"] = auditor.strip()
                with st.spinner("Re-validating…"):
                    try:
                        result = api_submit_correction(invoice_id, auditor.strip(), field, value, comment)
                    except AgentError as exc:
                        st.error(f"Correction not saved: {exc}")
                    else:
                        outcome = result["revalidation"]
                        db_clear_cache()
                        st.success(f"Correction saved. Run {outcome['run_number']}: {DECISION_LABELS[outcome['recommendation']]}.")
                        st.rerun()

        with st.expander("Add a note without changing any value"):
            note = st.text_area("Note", key="note_text", height=80)
            if st.button("Save note"):
                if not st.session_state.get("auditor") or not note.strip():
                    st.error("Enter your name in the correction form above and write a note.")
                else:
                    try:
                        api_add_note(invoice_id, st.session_state["auditor"], note.strip())
                        db_clear_cache()
                        st.success("Note saved.")
                    except AgentError as exc:
                        st.error(f"Note not saved: {exc}")

        if st.button("Re-validate without changes", help="Useful after the ERP data or rules have changed."):
            with st.spinner("Re-validating…"):
                try:
                    outcome = api_revalidate(invoice_id)
                    db_clear_cache()
                    st.success(f"Run {outcome['run_number']}: {DECISION_LABELS[outcome['recommendation']]}.")
                    st.rerun()
                except AgentError as exc:
                    st.error(f"Re-validation failed: {exc}")

        feedback = db_feedback(invoice_id)
        if feedback:
            st.subheader("Feedback history")
            st.dataframe(
                [{"When": f["corrected_at"], "By": f["corrected_by"],
                  "Change": f"{f['field_name']}: {f['original_value'] or 'empty'} → {f['corrected_value']}" if f["feedback_type"] == "correction" else "Note",
                  "Comment": f["comment"] or "", "Re-validated": f["revalidated"] if f["feedback_type"] == "correction" else None}
                 for f in feedback],
                hide_index=True, use_container_width=True,
            )


    # ------------------------------------------------------------------- text
    with text_tab:
        if record["translated_text"]:
            original_col, translated_col = st.columns(2)
            original_col.markdown(f"**Original ({esc(record['source_language'])})**")
            original_col.text(record["raw_extracted_text"])
            translated_col.markdown("**English translation**")
            translated_col.text(record["translated_text"])
        else:
            st.text(record["raw_extracted_text"] or "")
        st.caption(f"Exactly as read from {record['file_name']}. Amounts are always taken from the original text, never from the translation.")


    # ---------------------------------------------------------------- history
    with history_tab:
        for run in history:
            st.markdown(f"**Run {run['run_number']}** ({'first audit' if run['trigger'] == 'initial' else 're-validation'}), "
                        f"{run['created_at']:%d %b %Y %H:%M} — {decision_badge(run['recommendation'])}", unsafe_allow_html=True)
            st.caption(run["summary"])
        html_col, json_col = st.columns([1, 1])
        try:
            html_col.download_button("Download latest report (HTML)", api_report_html(invoice_id),
                                     file_name=f"{shown.get('invoice_number') or invoice_id}.html", mime="text/html")
        except AgentError as exc:
            html_col.caption(f"HTML report unavailable: {exc}")
        json_col.download_button("Download latest report (JSON)", json.dumps(report, indent=2, ensure_ascii=False),
                                 file_name=f"{shown.get('invoice_number') or invoice_id}.json", mime="application/json")


def ask_page() -> None:
    """Natural-language questions about processed invoices."""
    st.title("Ask about invoices")
    lede("Counts, lists and totals are answered straight from the audit records. Other questions are answered from the "
               "invoice text and audit reports, and each answer is checked for relevance and grounding before it is shown.")

    try:
        frame = db_invoices()
    except Exception as exc:
        st.error(f"Could not load invoices: {exc}")
        st.stop()

    scope_options = [None] + frame["invoice_id"].tolist() if not frame.empty else [None]
    labels = {None: "All processed invoices"}
    labels.update({row.invoice_id: f"{row.invoice_number or '(no number)'} — {row.vendor_name}" for row in frame.itertuples()})
    scope = st.selectbox("Search in", scope_options, format_func=labels.get)

    if "conversation" not in st.session_state:
        st.session_state["conversation"] = []

    for turn in st.session_state["conversation"]:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(f"{esc(turn['question'])}  \n<span class='quiet'>{esc(turn['scope'])}</span>", unsafe_allow_html=True)
        with st.chat_message("assistant", avatar=":material/fact_check:"):
            result = turn["result"]
            if "error" in result:
                st.error(result["error"])
                continue
            if result["route"] == "rag" and not result["accepted"]:
                st.warning("No answer passed the quality check after several retrieval attempts. "
                           "This is the best attempt; verify it against the sources.")
            st.markdown(result["answer"])
            details = []
            if result["route"] == "sql":
                details.append("Answered from the audit records")
            else:
                scores = result.get("scores") or {}
                if scores:
                    details.append(f"Relevance {scores['answer_relevance']:.2f}, grounding {scores['groundedness']:.2f}, "
                                   f"context {scores['context_relevance']:.2f}")
                details.append(f"{len(result.get('attempts') or [])} retrieval attempt(s)")
            if result.get("cached"):
                details.append("repeated question, served from cache")
            st.caption("; ".join(details))
            if result.get("sources"):
                with st.expander(f"Sources ({len(result['sources'])})"):
                    for source in result["sources"]:
                        kind = "audit report" if source["source_type"] == "report" else "invoice text"
                        st.markdown(f"<div class='source'><b>{esc(source['invoice_number'] or '(no number)')}</b>, {kind}<br>"
                                    f"<span class='quiet'>{esc(source['excerpt'])}</span></div>", unsafe_allow_html=True)

    if not st.session_state["conversation"]:
        st.caption("For example: “Why was INV-1001 flagged?”, “How many invoices were rejected?”, "
                   "“What is the total amount of approved invoices?”")

    question = st.chat_input("Ask a question about the processed invoices")
    if question:
        with st.spinner("Searching the audit records…"):
            try:
                result = api_ask(question, scope)
            except AgentError as exc:
                result = {"error": str(exc)}
        st.session_state["conversation"].append({"question": question, "scope": labels[scope], "result": result})
        st.rerun()


def intake_page() -> None:
    """Intake: add invoices and see every file the monitor has picked up."""
    st.title("Intake")
    lede("Add invoices here or copy them into the incoming folder. Each file is checked against the audit trail by its "
               "content, so a renamed copy of an invoice that was already audited is recorded as a duplicate and not audited again.")

    uploads = st.file_uploader("Invoice files (PDF, DOCX, PNG, JPG, TIFF)", type=["pdf", "docx", "png", "jpg", "jpeg", "tif", "tiff"],
                               accept_multiple_files=True)
    if uploads and st.button("Add to the incoming folder", type="primary"):
        for upload in uploads:
            try:
                saved = api_upload(upload.name, upload.getvalue())
                st.success(f"{upload.name} added as {saved['file_name']}. It will appear below within a few seconds.")
            except AgentError as exc:
                st.error(f"{upload.name} was not added: {exc}")
        db_clear_cache()

    head_col, refresh_col = st.columns([4, 1])
    head_col.subheader("Detected files")
    if refresh_col.button("Refresh", use_container_width=True):
        db_clear_cache()
        st.rerun()

    try:
        events = db_file_events()
    except Exception as exc:
        st.error(f"Could not load the file log: {exc}")
        st.stop()
    if events.empty:
        st.caption("No files have been detected yet.")
        st.stop()

    STATUS_LABELS = {"processed": "Audited", "duplicate": "Duplicate, skipped", "failed": "Failed",
                     "unsupported": "Unsupported type", "processing": "In progress"}
    st.dataframe(
        events.assign(status=events["status"].map(STATUS_LABELS))[["file_name", "status", "error_message", "detected_at"]],
        hide_index=True, use_container_width=True,
        column_config={"file_name": "File", "status": "Result", "error_message": "Details",
                       "detected_at": st.column_config.DatetimeColumn("Detected", format="D MMM YYYY, HH:mm")},
    )

    failed = events[events["status"] == "failed"]
    if not failed.empty:
        st.subheader("Retry a failed file")
        choice = st.selectbox("Failed file", failed["id"].tolist(),
                              format_func=lambda event_id: failed.set_index("id").loc[event_id, "file_name"])
        if st.button("Retry processing"):
            with st.spinner("Processing…"):
                try:
                    outcome = api_retry_file(int(choice))
                    db_clear_cache()
                    st.success(f"Retry finished with result: {STATUS_LABELS.get(outcome['status'], outcome['status'])}.")
                except AgentError as exc:
                    st.error(f"Retry failed: {exc}")


# ============================================================================
# Navigation
# ============================================================================

def _service_status() -> None:
    """Shows in the sidebar what is unavailable, and nothing when all is well."""
    try:
        db_check_database()
    except Exception as exc:
        st.sidebar.error(f"Audit database unavailable: {exc}")
    try:
        health = api_health()
    except AgentError as exc:
        st.sidebar.error(str(exc) + " Corrections, uploads and questions are disabled until it is back.")
        return
    problems = [f"{name}: {state}" for name, state in health.get("dependencies", {}).items() if state != "ok"]
    if problems:
        st.sidebar.warning("Service problems — " + "; ".join(problems))
    missing = [role for role, model in health.get("models", {}).items() if model == "not configured"]
    if missing:
        st.sidebar.info(
            "Language models not configured: " + ", ".join(missing) +
            ". Invoices are still audited by rules; translation, AI summaries and questions are limited."
        )


def main() -> None:
    st.set_page_config(page_title="Invoice Auditor", page_icon="🧾", layout="wide", initial_sidebar_state="expanded")
    apply_style()
    PAGES.update({
        "queue": st.Page(queue_page, title="Review queue", icon=":material/inbox:", default=True),
        "invoice": st.Page(invoice_page, title="Invoice", icon=":material/receipt_long:", url_path="invoice-detail"),
        "ask": st.Page(ask_page, title="Ask about invoices", icon=":material/chat:", url_path="ask"),
        "intake": st.Page(intake_page, title="Intake", icon=":material/upload_file:", url_path="intake"),
    })
    navigation = st.navigation(list(PAGES.values()))
    st.sidebar.caption("Invoice Auditor")
    _service_status()
    navigation.run()


if __name__ == "__main__":  # streamlit runs this file as __main__; tests import it without starting the app
    main()
