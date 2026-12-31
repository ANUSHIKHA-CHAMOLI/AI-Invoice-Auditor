"""Mock ERP service (its own container): read-only purchase order, vendor and SKU lookups.

This service is the only route to ERP master data. It connects to PostgreSQL
as `erp_svc`, a role that can read the `erp` schema and nothing else.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("mock_erp")


class Vendor(BaseModel):
    vendor_id: str
    vendor_name: str
    country: str | None
    currency: str


class Sku(BaseModel):
    item_code: str
    description: str | None
    category: str | None
    uom: str | None
    tax_rate_pct: Decimal


class PoLine(BaseModel):
    line_number: int
    item_code: str
    description: str
    quantity: Decimal
    unit_price: Decimal
    currency: str


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    po_date: str | None
    currency: str
    status: str
    line_items: list[PoLine]


def _engine() -> Engine:
    required = ("ERP_DB_HOST", "ERP_DB_NAME", "ERP_DB_USER", "ERP_DB_PASSWORD")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")
    url = URL.create(
        "postgresql+psycopg", username=os.environ["ERP_DB_USER"], password=os.environ["ERP_DB_PASSWORD"],
        host=os.environ["ERP_DB_HOST"], port=int(os.getenv("ERP_DB_PORT", "5432")), database=os.environ["ERP_DB_NAME"],
        query={"options": "-c search_path=erp"},
    )
    return create_engine(url, pool_size=5, max_overflow=5, pool_pre_ping=True, connect_args={"connect_timeout": 5})


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = _engine()
    try:
        # Fail fast: refuse to start if the database is unreachable or the schema is missing.
        with engine.connect() as conn:
            count = conn.execute(text("SELECT count(*) FROM purchase_orders")).scalar_one()
        logger.info("Connected to ERP schema (%s purchase orders)", count)
    except Exception as exc:
        logger.critical("Cannot reach ERP database: %s", exc)
        engine.dispose()
        raise
    app.state.engine = engine
    yield
    engine.dispose()


app = FastAPI(title="Mock ERP", version="1.0.0", lifespan=lifespan)


def _rows(sql: str, **params: Any) -> list[dict[str, Any]]:
    with app.state.engine.connect() as conn:
        return [dict(row) for row in conn.execute(text(sql), params).mappings()]


@app.get("/health")
def health() -> dict:
    try:
        _rows("SELECT 1")
    except Exception as exc:  # pragma: no cover - exercised only when the DB disappears
        raise HTTPException(status_code=503, detail=f"database unavailable: {exc}") from exc
    return {"status": "ok"}


@app.get("/po/{po_number}", response_model=PurchaseOrder)
def get_purchase_order(po_number: str) -> PurchaseOrder:
    headers = _rows(
        "SELECT po_number, vendor_id, po_date::text AS po_date, currency, status "
        "FROM purchase_orders WHERE upper(po_number) = upper(:po)", po=po_number.strip(),
    )
    if not headers:
        raise HTTPException(status_code=404, detail=f"Purchase order {po_number} not found")
    lines = _rows(
        "SELECT line_number, item_code, description, quantity, unit_price, currency "
        "FROM po_line_items WHERE po_number = :po ORDER BY line_number", po=headers[0]["po_number"],
    )
    return PurchaseOrder(**headers[0], line_items=[PoLine(**line) for line in lines])


@app.get("/vendor/{vendor_id}", response_model=Vendor)
def get_vendor(vendor_id: str) -> Vendor:
    rows = _rows("SELECT vendor_id, vendor_name, country, currency FROM vendors WHERE upper(vendor_id) = upper(:id)",
                 id=vendor_id.strip())
    if not rows:
        raise HTTPException(status_code=404, detail=f"Vendor {vendor_id} not found")
    return Vendor(**rows[0])


@app.get("/sku/{sku_code}", response_model=Sku)
def get_sku(sku_code: str) -> Sku:
    rows = _rows("SELECT item_code, description, category, uom, tax_rate_pct FROM sku_master WHERE upper(item_code) = upper(:code)",
                 code=sku_code.strip())
    if not rows:
        raise HTTPException(status_code=404, detail=f"SKU {sku_code} not found")
    return Sku(**rows[0])
