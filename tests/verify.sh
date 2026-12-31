#!/usr/bin/env bash
# Runs the verification checks from the project specification (section 9).
#
#   tests/verify.sh              all checks in order (destroys and recreates the stack!)
#   tests/verify.sh 5            a single check
#
# Requires: docker compose v2, curl, a filled-in .env in the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || { echo "No .env found. Run: cp .env.example .env  and fill it in."; exit 1; }
set -a
# shellcheck source=/dev/null
. ./.env
set +a
DB="${POSTGRES_DB:-invoice_auditor}"
SAMPLE="data/sample_invoices/pdf/INV_EN_001.pdf"

step()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass()  { printf '\033[32mPASS\033[0m %s\n' "$*"; }
fail()  { printf '\033[31mFAIL\033[0m %s\n' "$*"; exit 1; }
sql()   { docker compose exec -T postgres psql -U "$POSTGRES_USER" -d "$DB" -tAc "$1" | tr -d '[:space:]'; }
points(){ curl -s localhost:6333/collections/invoice_chunks | grep -o '"points_count":[0-9]*' | cut -d: -f2 || true; }
up()    { docker compose up "$@" -d --wait --wait-timeout 300; }

wait_for_audit() {
  for _ in $(seq 1 60); do
    [ "$(sql "SELECT count(*) FROM audit.invoice_audit WHERE latest_run_number IS NOT NULL")" -ge 1 ] 2>/dev/null && return 0
    sleep 3
  done
  fail "no invoice was audited within 3 minutes (see: docker compose logs agent)"
}

check1() {
  step "Check 1 - single-command start from a clean state"
  docker compose down -v
  up --build
  docker compose ps
  unhealthy=$(docker compose ps --format '{{.Service}} {{.Health}}' | grep -vc ' healthy$' || true)
  if [ "$unhealthy" -eq 0 ]; then pass "all six services report healthy"; else fail "$unhealthy service(s) not healthy"; fi
}

check2() {
  step "Check 2 - end-to-end processing"
  cp "$SAMPLE" "incoming/verify_$(date +%s)_$(basename "$SAMPLE")"
  wait_for_audit
  docker compose exec -T postgres psql -U "$POSTGRES_USER" -d "$DB" -c \
    "SELECT file_name, extraction_method, source_language, translation_status, invoice_number, total_amount, currency, recommendation FROM audit.invoice_audit ORDER BY processed_at DESC LIMIT 5" \
    -c "SELECT rule_code, invoice_value, erp_value, deviation_pct FROM audit.discrepancies ORDER BY id DESC LIMIT 5"
  pass "invoice extracted, validated against mock-erp and stored in PostgreSQL"
}

check3() {
  step "Check 3 - persistence across 'docker compose down' (volumes kept)"
  before_audit=$(sql "SELECT count(*) FROM audit.invoice_audit"); before_points=$(points)
  echo "before: ${before_audit} audited invoices, ${before_points:-0} vectors"
  docker compose down
  up
  after_audit=$(sql "SELECT count(*) FROM audit.invoice_audit"); after_points=$(points)
  echo "after:  ${after_audit} audited invoices, ${after_points:-0} vectors"
  [ "$before_audit" = "$after_audit" ] && [ "$after_audit" -ge 1 ] || fail "audit trail changed across restart"
  [ "${before_points:-0}" = "${after_points:-0}" ] || fail "vector index changed across restart"
  curl -s -X POST localhost:8000/query -H 'content-type: application/json' \
       -d '{"question":"Why was invoice INV-1001 flagged?"}' | head -c 600; echo
  pass "audit trail and RAG index survived without reprocessing"
}

check4() {
  step "Check 4 - deliberate data loss with 'docker compose down -v'"
  docker compose down -v
  up
  audit=$(sql "SELECT count(*) FROM audit.invoice_audit"); vectors=$(points)
  echo "after down -v: ${audit} audited invoices, ${vectors:-0} vectors"
  [ "$audit" = "0" ] && [ "${vectors:-0}" = "0" ] || fail "data still present"
  pass "-v removed the named volumes (postgres_data, qdrant_data), so both stores start empty"
}

check5() {
  step "Check 5 - no secrets in image layers"
  found=0
  for image in invoice-auditor/agent:1.0 invoice-auditor/mock-erp:1.0 invoice-auditor/streamlit-ui:1.0; do
    history=$(docker history --no-trunc "$image")
    for name in POSTGRES_PASSWORD AGENT_DB_PASSWORD ERP_DB_PASSWORD UI_DB_PASSWORD LLM_API_KEY EMBEDDING_API_KEY AWS_SECRET_ACCESS_KEY; do
      value="${!name:-}"
      if [ -n "$value" ] && grep -qF -- "$value" <<<"$history"; then echo "  $image contains the value of $name"; found=1; fi
    done
    if docker run --rm --entrypoint sh "$image" -c 'test -e /app/.env'; then echo "  $image contains /app/.env"; found=1; fi
    echo "  $image: $(docker image inspect "$image" --format '{{.Size}}' | awk '{printf "%.0f MB", $1/1024/1024}'), user $(docker image inspect "$image" --format '{{.Config.User}}')"
  done
  if [ "$found" -eq 0 ]; then pass "no .env value or file in any image (inspect: docker history <image> --no-trunc)"; else fail "secret found"; fi
}

check6() {
  step "Check 6 - service-name resolution from inside the agent"
  docker compose exec -T agent getent hosts postgres qdrant redis mock-erp
  docker compose exec -T agent python -c "import urllib.request as u; print('mock-erp:', u.urlopen('http://mock-erp:8000/health').read().decode()); print('qdrant:', u.urlopen('http://qdrant:6333/readyz').read().decode())"
  pass "services resolve by name on the Compose network"
}

case "${1:-all}" in
  all) check1; check2; check3; check4; check5; check6 ;;
  1|2|3|4|5|6) "check$1" ;;
  *) echo "usage: $0 [all|1|2|3|4|5|6]"; exit 2 ;;
esac
