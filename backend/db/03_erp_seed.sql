-- Loads the ERP master data from the provided JSON files, unchanged:
--   data/ERP_mockdata/vendors.json, sku_master.json, "PO Records.json"
-- compose.yaml mounts that folder read-only at /seed/erp in the postgres container.
-- pg_read_file needs superuser rights, which the init phase has.

SET search_path TO erp;

INSERT INTO vendors (vendor_id, vendor_name, country, currency)
SELECT v->>'vendor_id', v->>'vendor_name', v->>'country', v->>'currency'
FROM jsonb_array_elements(pg_read_file('/seed/erp/vendors.json')::jsonb) AS v;

INSERT INTO sku_master (item_code, description, category, uom, tax_rate_pct)
SELECT s->>'item_code', s->>'description', s->>'category', s->>'uom', (s->>'gst_rate')::numeric
FROM jsonb_array_elements(pg_read_file('/seed/erp/sku_master.json')::jsonb) AS s;

-- The PO file has no header currency or date: the header currency is the currency of
-- the PO's lines, and SKUs referenced only by a PO line get their description from it.
WITH po AS (
    SELECT p FROM jsonb_array_elements(pg_read_file('/seed/erp/PO Records.json')::jsonb) AS p
)
INSERT INTO purchase_orders (po_number, vendor_id, currency)
SELECT p->>'po_number', p->>'vendor_id', p->'line_items'->0->>'currency' FROM po;

WITH line AS (
    SELECT p->>'po_number' AS po_number, l.value AS item, l.ordinality AS line_number
    FROM jsonb_array_elements(pg_read_file('/seed/erp/PO Records.json')::jsonb) AS p,
         jsonb_array_elements(p->'line_items') WITH ORDINALITY AS l
)
INSERT INTO po_line_items (po_number, line_number, item_code, description, quantity, unit_price, currency)
SELECT po_number, line_number, item->>'item_code', item->>'description',
       (item->>'qty')::numeric, (item->>'unit_price')::numeric, item->>'currency'
FROM line;

UPDATE sku_master s SET description = l.description
FROM (SELECT DISTINCT ON (item_code) item_code, description FROM po_line_items ORDER BY item_code, id) l
WHERE s.item_code = l.item_code AND s.description IS NULL;

DO $$
BEGIN
    IF (SELECT count(*) FROM purchase_orders) = 0 THEN
        RAISE EXCEPTION 'ERP seed loaded no purchase orders; check the /seed/erp mount';
    END IF;
END $$;

RESET search_path;
