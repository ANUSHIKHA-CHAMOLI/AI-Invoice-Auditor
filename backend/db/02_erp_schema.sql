-- ERP master data served by the mock-erp service.
-- Runs once, on the first start of an empty PostgreSQL volume.
-- The rows come from data/ERP_mockdata/*.json (loaded by 03_erp_seed.sql).

SET search_path TO erp;

CREATE TABLE vendors (
    vendor_id    VARCHAR(32)  PRIMARY KEY,
    vendor_name  VARCHAR(255) NOT NULL,
    country      VARCHAR(64),
    currency     CHAR(3)      NOT NULL
);

CREATE TABLE sku_master (
    item_code    VARCHAR(64)  PRIMARY KEY,
    description  TEXT,
    category     VARCHAR(64),
    uom          VARCHAR(32),
    tax_rate_pct NUMERIC(5,2) NOT NULL
);

CREATE TABLE purchase_orders (
    po_number    VARCHAR(64)  PRIMARY KEY,
    vendor_id    VARCHAR(32)  NOT NULL REFERENCES vendors(vendor_id),
    po_date      DATE,
    currency     CHAR(3)      NOT NULL,
    status       VARCHAR(16)  NOT NULL DEFAULT 'open'
);

CREATE TABLE po_line_items (
    id           BIGSERIAL     PRIMARY KEY,
    po_number    VARCHAR(64)   NOT NULL REFERENCES purchase_orders(po_number),
    line_number  INTEGER       NOT NULL,
    item_code    VARCHAR(64)   NOT NULL REFERENCES sku_master(item_code),
    description  TEXT          NOT NULL,
    quantity     NUMERIC(12,3) NOT NULL,
    unit_price   NUMERIC(14,4) NOT NULL,
    currency     CHAR(3)       NOT NULL,
    UNIQUE (po_number, line_number)
);

CREATE INDEX idx_po_line_items_po ON po_line_items (po_number);

RESET search_path;
