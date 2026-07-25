-- database/schema.sql
-- ─────────────────────────────────────────────────────────────
-- Canonical AgentProcure schema (PostgreSQL flavour).
--
-- This file was reconstructed from the INSERT statements in
-- synthetic_data/generate_data.py and the queries in modules/ and
-- streamlit_app/ (the original schema.sql referenced by
-- database/db_connect.py was never committed to the repo).
--
-- For the bundled, server-less SQLite fixture, database/db_connect.py
-- translates this DDL automatically (SERIAL -> INTEGER PRIMARY KEY, etc.)
-- so the same schema definition drives both backends.
--
-- Postgres setup:
--   createdb agentprocure
--   psql -d agentprocure -f database/schema.sql
-- ─────────────────────────────────────────────────────────────

-- 45 electronic components with a known class label used as the
-- Random Forest target (Commodity / Critical / Custom).
CREATE TABLE IF NOT EXISTS component_master (
    part_no          VARCHAR(40) PRIMARY KEY,
    description      VARCHAR(120),
    category         VARCHAR(40),
    sub_category     VARCHAR(40),
    component_class  VARCHAR(20),
    unit_cost_avg    NUMERIC(12,4),
    weight_class     VARCHAR(4),
    lifecycle_status VARCHAR(20)
);

-- Suppliers. supplier_id is auto-assigned (1..N in insertion order).
CREATE TABLE IF NOT EXISTS supplier_master (
    supplier_id    SERIAL PRIMARY KEY,
    supplier_name  VARCHAR(80),
    country        VARCHAR(40),
    region         VARCHAR(40),
    city           VARCHAR(40),
    supplier_tier  INTEGER,
    payment_terms  VARCHAR(20),
    status         VARCHAR(20),
    iso_certified  BOOLEAN
);

-- Approved Vendor List: which suppliers are qualified for which part.
CREATE TABLE IF NOT EXISTS approved_vendor_list (
    avl_id               SERIAL PRIMARY KEY,
    part_no              VARCHAR(40) REFERENCES component_master(part_no),
    supplier_id          INTEGER REFERENCES supplier_master(supplier_id),
    qualification_status VARCHAR(20),
    qualified_date       DATE,
    UNIQUE (part_no, supplier_id)
);

-- Purchase-order history (one row per PO line). Drives supplier
-- performance metrics, risk features, and price forecasting.
CREATE TABLE IF NOT EXISTS po_history (
    po_line_id           SERIAL PRIMARY KEY,
    po_number            VARCHAR(30),
    part_no              VARCHAR(40) REFERENCES component_master(part_no),
    supplier_id          INTEGER REFERENCES supplier_master(supplier_id),
    quantity             INTEGER,
    unit_price           NUMERIC(14,4),
    po_date              DATE,
    promised_date        DATE,
    actual_delivery_date DATE,
    on_time_flag         BOOLEAN,
    quality_status       VARCHAR(20),
    reject_quantity      INTEGER
);

-- Uploaded BOM lines (used by the dashboard / persistence layer).
CREATE TABLE IF NOT EXISTS bom_input (
    bom_line_id       SERIAL PRIMARY KEY,
    part_no           VARCHAR(40),
    quantity_required INTEGER,
    uploaded_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Persisted sourcing recommendations produced by the optimizer.
CREATE TABLE IF NOT EXISTS sourcing_recommendations (
    rec_id               SERIAL PRIMARY KEY,
    part_no              VARCHAR(40),
    recommended_supplier VARCHAR(80),
    topsis_score         NUMERIC(10,4),
    landed_cost          NUMERIC(14,4),
    risk_score           INTEGER,
    scenario             VARCHAR(30),
    created_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
