#!/usr/bin/env bash
# Runs once, on the first start of an empty PostgreSQL volume.
# Creates one login role per application service and the three schemas,
# then grants each role only what its service is allowed to touch:
#
#   agent_svc  owns  audit + langgraph   (the only writer of application data)
#   erp_svc    reads erp                 (mock-erp is the only route to ERP data)
#   ui_svc     reads audit               (the dashboard never writes)
#
# Passwords come from the environment (env_file), never from this file.
#
# Only `set -e`: the postgres entrypoint *sources* this file when it is not
# executable (e.g. after extracting on Windows), and stricter options would
# leak into the entrypoint itself.
set -e

: "${AGENT_DB_PASSWORD:?AGENT_DB_PASSWORD must be set in .env}"
: "${ERP_DB_PASSWORD:?ERP_DB_PASSWORD must be set in .env}"
: "${UI_DB_PASSWORD:?UI_DB_PASSWORD must be set in .env}"

psql -v ON_ERROR_STOP=1 \
     --username "$POSTGRES_USER" \
     --dbname "$POSTGRES_DB" \
     -v agent_pw="$AGENT_DB_PASSWORD" \
     -v erp_pw="$ERP_DB_PASSWORD" \
     -v ui_pw="$UI_DB_PASSWORD" \
     -v db_name="$POSTGRES_DB" <<'SQL'
CREATE ROLE agent_svc LOGIN PASSWORD :'agent_pw';
CREATE ROLE erp_svc   LOGIN PASSWORD :'erp_pw';
CREATE ROLE ui_svc    LOGIN PASSWORD :'ui_pw';

REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE :"db_name" TO agent_svc, erp_svc, ui_svc;

CREATE SCHEMA erp       AUTHORIZATION CURRENT_USER;
CREATE SCHEMA audit     AUTHORIZATION agent_svc;
CREATE SCHEMA langgraph AUTHORIZATION agent_svc;

-- mock-erp: read-only access to the ERP schema.
GRANT USAGE ON SCHEMA erp TO erp_svc;
ALTER DEFAULT PRIVILEGES IN SCHEMA erp GRANT SELECT ON TABLES TO erp_svc;

-- streamlit-ui: read-only access to the audit schema, including tables the
-- agent creates later (the agent owns and migrates that schema).
GRANT USAGE ON SCHEMA audit TO ui_svc;
ALTER DEFAULT PRIVILEGES FOR ROLE agent_svc IN SCHEMA audit GRANT SELECT ON TABLES TO ui_svc;
SQL

echo "Roles and schemas created."
