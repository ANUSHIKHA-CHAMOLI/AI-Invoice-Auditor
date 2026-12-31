# AI Invoice Auditor

A containerised, multilingual invoice validation system. Invoices dropped into a
folder are read (PDF, DOCX, scanned images), translated to English when needed,
checked for completeness and arithmetic, compared with ERP purchase orders, and
given a recommendation: **approve**, **manual review** or **reject**. Every
decision and its evidence is stored in PostgreSQL. Auditors review, correct and
re-validate invoices in a web dashboard and can ask questions about them in plain
language.

The project runs on the **provided project files, unchanged**:

| Provided file | Where it lives | How it is used |
|---|---|---|
| `requirements.txt` | repository root | Installed in every image (each service takes the lines it needs). |
| `config.zip` → `rules.yml` | `config/rules.yml` | Mounted into the agent; drives every validation rule and decision policy. |
| `data.zip` → ERP JSON | `data/ERP_mockdata/` | Loaded into PostgreSQL on first start; served by mock-erp. |
| `data.zip` → sample invoices | `data/sample_invoices/` | The test dataset. |

One file is added next to them: `constraints.txt` (see [section 10](#10-design-decisions-and-trade-offs)).

---

## Contents

1. [Architecture](#1-architecture)
2. [Quick start from a clean checkout](#2-quick-start-from-a-clean-checkout)
3. [Configuring the language and embedding models](#3-configuring-the-language-and-embedding-models)
4. [Using the dashboard](#4-using-the-dashboard)
5. [Verification checks](#5-verification-checks)
6. [How an invoice is processed](#6-how-an-invoice-is-processed)
7. [Data architecture](#7-data-architecture)
8. [How config/rules.yml is applied](#8-how-configrulesyml-is-applied)
9. [Testing](#9-testing)
10. [Design decisions and trade-offs](#10-design-decisions-and-trade-offs)
11. [Project structure](#11-project-structure)
12. [What has and has not been verified](#12-what-has-and-has-not-been-verified)

---

## 1. Architecture

Six containers on one Compose-created bridge network. Services reach each other
by service name on the **container** port; the host ports exist only for your
browser and tools.

```mermaid
flowchart LR
    browser([Auditor's browser]) -- ":8501" --> ui
    folder[/incoming folder\nbind mount/] --> agent

    subgraph net [Compose network: auditor]
        ui[streamlit-ui\n:8501]
        agent[agent\n:8000\nLangGraph workflow + RAG]
        erp[mock-erp\nhost 8001 → :8000]
        pg[(postgres:16\nlanggraph · erp · audit)]
        qd[(qdrant\nvector index)]
        rd[(redis:7\ncache, no volume)]
    end

    ui -- "HTTP: corrections,\nre-validate, questions" --> agent
    ui -. "SELECT audit.*\n(read-only role)" .-> pg
    agent -- "GET /po /vendor /sku" --> erp
    erp -. "SELECT erp.*\n(read-only role)" .-> pg
    agent -. "writes audit.*,\nlanggraph.*" .-> pg
    agent -. "vectors" .-> qd
    agent -. "llm:* / translation:* / rag:*" .-> rd
    agent -. "LangChain (in-process):\nBedrock · Groq · Hugging Face" .-> models([Company LLM +\nembedding models])
```

| Service | Image | Host → container | Responsibility |
|---|---|---|---|
| `agent` | `invoice-auditor/agent:1.0` (built) | 8000 → 8000 | Folder monitor, LangGraph audit workflow, RAG pipeline, HTTP API, health endpoint. **The only writer of application data.** |
| `mock-erp` | `invoice-auditor/mock-erp:1.0` (built) | 8001 → 8000 | FastAPI lookups `/po/{po}`, `/vendor/{id}`, `/sku/{code}` over the `erp` schema. **The only route to ERP data.** |
| `streamlit-ui` | `invoice-auditor/streamlit-ui:1.0` (built) | 8501 → 8501 | Human-in-the-loop dashboard. Reads the `audit` schema; every change goes through the agent. |
| `postgres` | `postgres:16.4` | 5432 → 5432 | System of record: LangGraph checkpoints, ERP master data, audit trail. Named volume. |
| `qdrant` | `qdrant/qdrant:v1.13.6` | 6333 → 6333 | Vector index, derived from PostgreSQL and rebuildable. Named volume. Version matches `qdrant-client<1.14`. |
| `redis` | `redis:7.4.1` | 6379 → 6379 | Disposable cache for model responses, translations and RAG answers. No volume. |

The service boundaries are enforced by PostgreSQL itself, not by convention.
Each application service logs in as its own role:

| Role | Can do | Cannot do |
|---|---|---|
| `agent_svc` | own and write `audit`, `langgraph` | read `erp` (`permission denied for schema erp`) |
| `erp_svc` | `SELECT` on `erp` | anything else |
| `ui_svc` | `SELECT` on `audit` (session forced read-only) | write anything, read `erp` |

---

## 2. Quick start from a clean checkout

**Prerequisites:** Docker Engine 23 or later with Compose v2 (`docker compose version`; builds use
BuildKit, the default since Engine 23, for the per-Dockerfile ignore files), about 4 GB of free disk space, and internet access to pull images and
Python packages on the first build. The first agent build installs the full requirements and
takes several minutes.

```bash
# 1. Create your environment file and set real passwords.
cp .env.example .env
#    Edit .env: change every change-me-* value. Leave the model fields empty
#    for now if you do not yet have your company's model details (see section 3).

# 2. Build and start everything.
docker compose up --build -d

# 3. Wait until all six services are healthy.
docker compose ps

# 4. Open the dashboard.
#    http://localhost:8501

# 5. Feed it the provided sample invoices (or upload them on the dashboard's Intake page).
cp data/sample_invoices/pdf/* data/sample_invoices/images/* incoming/
```

Within a few seconds the invoices appear in the Review queue. Expected outcomes
with the provided dataset and `rules.yml`:

| Invoice | Decision | Why |
|---|---|---|
| `INV_EN_001.pdf` (INV-1001) | Manual review | Gloves billed at 3.50 against a PO price of 3.00 (16.67 % > 5 % tolerance). |
| `INV_EN_002.pdf` (INV-1002) | Manual review | `rules.yml` requires an item code and line total for every line; the document has neither. Correct them on the dashboard to approve. |
| `INV_DE_004.pdf` (RE-2025-004) | Approve or review | Approve only if the translation confidence reaches `auto_approve_confidence_threshold` (0.95). |
| `INV_EN_005_scan.png` (INV-1005) | Manual review | Scan has no currency and no item codes (required fields). |
| `INV_EN_006_malformed.pdf` | Manual review | No invoice number and no currency. |
| `Actual_invoice.pdf` (debit note) | Reject | VND is not an accepted currency (`invalid_currency_action: reject`); also no PO and no line items. |

`tests/samples/` holds two more files: `INV_ES_003.pdf` (the Spanish invoice whose email
metadata is in the dataset but whose PDF is not) and `INV_DE_004.docx` (the German invoice as a
DOCX, as its email metadata describes). The DOCX is the same invoice as `INV_DE_004.pdf`, so
if you add both, the second is flagged as a duplicate invoice number — intended behaviour.

Useful endpoints: agent API docs at <http://localhost:8000/docs>, health at
<http://localhost:8000/health>, mock ERP at <http://localhost:8001/po/PO-1001>.

**Linux hosts:** the `incoming/` folder is a bind mount. The agent runs as UID 1000
by default. If your user has a different UID (`id -u`) and uploads from the
dashboard fail with a permission error, rebuild with your UID:
`docker compose build --build-arg APP_UID=$(id -u) agent`.

To stop: `docker compose down` (keeps all data). To wipe all data: `docker compose down -v`.

---

## 3. Configuring the language and embedding models

All model calls go through one gateway in the agent, built on the LangChain integrations
that the provided `requirements.txt` includes. Nothing in the code names a model or an
endpoint; everything comes from `.env`.

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `bedrock` (langchain-aws, `ChatBedrockConverse`) or `groq` (langchain-groq, `ChatGroq`) |
| `LLM_TRANSLATION_MODEL` | Translating non-English invoices (spec: Cohere Command R+) |
| `LLM_RAG_MODEL` | Answering questions (spec: Cohere Command R+) |
| `LLM_REASONING_MODEL` | Report summaries, RAG evaluation (ragas), query rewriting, matching invoice lines without item codes (spec: Nova Lite) |
| `LLM_API_KEY` | Groq API key. Not used for Bedrock. |
| `LLM_API_BASE` | Optional: Groq gateway base URL, or a Bedrock endpoint URL |
| `EMBEDDING_PROVIDER` | `bedrock` (`BedrockEmbeddings`) or `huggingface` (`HuggingFaceEndpointEmbeddings`) |
| `EMBEDDING_MODEL` | Bedrock embedding model ID, or Hugging Face hosted model ID |
| `EMBEDDING_API_BASE`, `EMBEDDING_API_KEY` | Hugging Face only: Inference Endpoint URL and token |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION` | Bedrock only (or use an instance role) |

> **Status:** the company model documentation has not been provided, so all model values are
> empty and no model names are assumed. Local Hugging Face models
> (`HuggingFaceEmbeddings`) are not offered because they need `sentence-transformers`, which is
> not in the provided requirements.

### 3.1 What works without models

With the model fields empty the stack still starts and is healthy. Invoices are extracted,
parsed and validated by rules; English invoices get a full decision. Non-English invoices are
flagged *translation unavailable* and go to manual review, report summaries are written by
rules, and natural-language questions return a clear "not configured" message. Counting,
listing and total questions still work because they are answered with SQL. The dashboard
sidebar shows which models are missing.

### 3.2 Connecting the company models

Fill in the variables above from your documentation, then:

```bash
docker compose up -d agent                           # restart the agent with the new .env
docker compose exec agent python -m llm             # one live call per model
```

`python -m llm` prints `ok` with a sample response (or the vector size for embeddings) for
each model, or the exact provider error. After that, re-validate invoices flagged
*translation unavailable* (Invoice page → *Correct and re-validate* → *Re-validate without
changes*); re-validation retries the translation. Invoices audited without an embedding model
are indexed automatically when the agent starts.

If the company network uses its own TLS certificate authority, the agent image also needs
that CA certificate; tell me how it is distributed and it can be added to the agent Dockerfile.

---

## 4. Using the dashboard

| Page | Purpose |
|---|---|
| **Review queue** | All audited invoices, rejected and manual-review first. Select a row to open it. |
| **Invoice** | The decision and summary, then tabs: *Checks* (discrepancies, missing fields, notes), *Invoice vs purchase order* (side-by-side lines with out-of-tolerance values highlighted), *Correct and re-validate*, *Document text* (original and English translation), *History* (every validation run, report downloads). The address bar links to the invoice on screen. |
| **Ask about invoices** | Questions in plain language, across all invoices or one. Shows sources and the RAG-triad scores. |
| **Intake** | Upload invoices and see every file the monitor detected, including duplicates and failures; retry failed files. |

**Corrections never overwrite the original extraction.** Each correction is inserted into
`audit.human_feedback`; the next validation run applies the latest correction for each field
in memory and records the values it validated in `audit.validation_runs.effective_values`.
Each re-validation is kept as a new run.

---

## 5. Verification checks

`tests/verify.sh` runs the six checks from the specification. Checks 1, 3 and 4 destroy and
recreate the stack, and 4 deletes all data.

```bash
tests/verify.sh          # all six, in order
tests/verify.sh 3        # just one
```

| Check | Commands | Expected result |
|---|---|---|
| 1. Single-command start | `docker compose down -v && docker compose up --build -d && docker compose ps` | All six services `healthy`. |
| 2. End-to-end | `cp data/sample_invoices/pdf/INV_EN_001.pdf incoming/`, then the dashboard or `audit.invoice_audit` | Extracted, validated via mock-erp, report stored, unit-price discrepancy recorded. |
| 3. Persistence | `docker compose down && docker compose up -d` | Same audit rows and vector count; questions about earlier invoices still answered; nothing reprocessed. |
| 4. Deliberate data loss | `docker compose down -v && docker compose up -d` | Audit trail and vector index empty. `-v` deleted the named volumes `postgres_data` and `qdrant_data`; plain `down` only removes containers. |
| 5. No secrets in images | `docker history invoice-auditor/agent:1.0 --no-trunc` (and the other two) | No `.env` values in any layer; `.env` never enters a build context (each `.dockerignore` is an allow-list) and supplied only at run time via `env_file`. |
| 6. Service-name resolution | `docker compose exec agent getent hosts postgres qdrant redis mock-erp` | Each name resolves on the Compose network. |

If only the Qdrant volume is lost, the agent notices at start-up that the collection is empty
while PostgreSQL has audited invoices, and rebuilds the index from the stored text (no file is
re-read and no OCR is repeated). Manual rebuild: `curl -X POST localhost:8000/index/rebuild`.

---

## 6. How an invoice is processed

```mermaid
flowchart LR
    A[File lands in incoming/] --> B{Monitor:\nSHA-256 checksum}
    B -- "already audited" --> D[file_events: duplicate]
    B -- "unsupported type" --> U[file_events: unsupported]
    B -- new --> C[extract] --> T[translate] --> P[parse] --> K[apply corrections]
    K --> V1[validate data] --> V2[validate against ERP] --> R[report] --> I[index in Qdrant]
    RV[Re-validate request] --> L[load extracted values] --> K
```

| Step | Agent | Uses a model | What it does |
|---|---|---|---|
| Monitor | Invoice Monitor | No | Polls the folder, checksums each file, records every file in `audit.file_events`, skips content already audited. Interrupted runs are resumed at start-up. |
| extract | Extractor | No | PyMuPDF for PDFs with a text layer (in reading order); PyMuPDF page rendering + Tesseract (`eng+deu+spa`) for scans and image-only PDFs; DOCX read with the standard library (tables kept as rows). Stores the full raw text. |
| translate | Translation | Yes | Detects the language from function-word frequency (built in; no detection package is in the requirements). Translates non-English text; confidence = the lower of the model's own confidence and the share of English vocabulary in the output. Cached in Redis. |
| parse | (part of extraction) | No | Deterministic multilingual parsing of header fields, amounts and line items from the **original** text, using the date formats in `rules.yml` first. |
| validate data | Invoice Data Validation | No | Completeness against `rules.yml`, line/subtotal/tax/total arithmetic, accepted currency, date checks, OCR and translation quality gates, duplicate invoice numbers. |
| validate against ERP | Business Validation | One sub-task | Calls mock-erp over HTTP; compares vendor, currency, quantities and unit prices with the PO and the tax rate with the SKU master. The model is used only to match an invoice line that has no item code when string similarity fails. |
| report | Reporting | Summary only | Applies the `rules.yml` policies, writes the summary, stores the run, discrepancies and full JSON report in PostgreSQL, and writes JSON + HTML report files to `reporting.output_dir`. |
| index | RAG Indexing | Embeddings | Chunks invoice text and report text (langchain-text-splitters) and writes them to Qdrant with `invoice_id`, `chunk_text`, `source_type`, `vendor`, `language` payloads. |

The audit workflow is a LangGraph state machine checkpointed to the `langgraph` schema
(`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`) after every step. A run that fails
part-way is resumed from its last completed step via *Retry* on the Intake page, or
automatically when the agent restarts.

**Questions** take one of two paths. Counts, lists and totals ("how many invoices were
rejected?") are answered with SQL over `audit.invoice_overview`. Everything else goes through
the RAG graph: retrieve (optionally filtered to one invoice) → augment (rerank and assemble
context) → generate → reflect. Reflection scores the answer with the RAG triad using **ragas**
(`ContextRelevance`, `ResponseGroundedness`, `ResponseRelevancy`); if ragas fails, a single
LLM-judge prompt is used instead and the answer records which evaluator ran. If the average is
not above 0.7, the query is rewritten using the evaluator's feedback and retrieval runs again
with a wider net, up to 3 retries; the best attempt is then shown with a warning. Accepted
answers are cached in Redis.

---

## 7. Data architecture

| Store | Holds | Survives `down` | Survives `down -v` |
|---|---|---|---|
| `incoming/` (bind mount) | Original invoice files. Never stored in a database. | Yes | Yes (host folder) |
| `reports_data` (named volume) | Generated JSON/HTML report files (`/app/outputs/reports`) | Yes | No |
| PostgreSQL (`postgres_data`) | Checkpoints, ERP master data, the complete audit trail | Yes | No |
| Qdrant (`qdrant_data`) | Vectors and chunk payloads, derived from PostgreSQL | Yes | No |
| Redis (no volume) | `llm:*` (every model call, via a LangChain cache), `translation:*`, `rag:*`, all with expiry | No | No |

The audit schema is in `backend/database.py` (`AUDIT_SCHEMA_SQL`)
and is applied by the agent at start-up. The ERP schema is in
[`backend/db/02_erp_schema.sql`](backend/db/02_erp_schema.sql); its rows are loaded by
[`backend/db/03_erp_seed.sql`](backend/db/03_erp_seed.sql) directly from the provided JSON files on the
first start of an empty volume.

| Table | Contents |
|---|---|
| `audit.file_events` | Every detected file: processed, duplicate, failed, unsupported. |
| `audit.invoice_audit` | One row per unique file: path and checksum (not the file), extraction method, full raw text, translation and confidence, typed fields (`DATE`, `NUMERIC`), leftovers in `JSONB`, latest decision, LangGraph thread id. |
| `audit.invoice_line_items` | One row per extracted line. |
| `audit.validation_runs` | One row per validation (initial and every re-validation), including the full report as `JSONB`. |
| `audit.discrepancies` | One row per finding per run: invoice value, ERP value or computed expected value, deviation %, severity. |
| `audit.human_feedback` | Append-only corrections and notes, with who, when and whether they were re-validated. |
| `audit.invoice_overview` (view) | Current values per invoice (extracted values overlaid with the latest run's validated values). |

---

## 8. How config/rules.yml is applied

`rules.yml` is used exactly as provided. Its field names are mapped to the engine's:

| rules.yml | Engine field | Note |
|---|---|---|
| `invoice_no` | `invoice_number` | |
| `vendor_id` | `vendor_name` | Invoices name the vendor; the vendor ID is resolved through the PO in the ERP. |
| `qty`, `total` (line item) | `quantity`, `line_total` | |
| `tolerances.price_difference_percent` | unit price vs PO | |
| `tolerances.quantity_difference_percent` | quantity vs PO | |
| `tolerances.tax_difference_percent` | tax amount vs subtotal × rate; invoice tax rate vs SKU rate | |
| `tolerances.line_item_math_tolerance_percent` | qty × price vs line total; line sum vs subtotal; subtotal + tax vs total | |
| `validation_policies.missing_field_action` | missing required fields | `flag` → manual review (as in the reference implementation, a missing required field blocks auto-approval) |
| `validation_policies.total_mismatch_action` | arithmetic mismatches | `manual_review` |
| `validation_policies.invalid_currency_action` | currency not in `accepted_currencies` | `reject` |
| `validation_policies.auto_approve_confidence_threshold` | minimum translation confidence to approve | 0.95 |
| `date_validation.accepted_formats` | tried first when parsing dates | then multilingual patterns ("10 de abril de 2025") |
| `date_validation.max_future_days`, `stale_invoice_days` | future date (high), stale invoice (low, informational) | |
| `reporting.output_dir`, `include_*` | report file location and HTML sections | |
| `data_types` | read; types are enforced by the parser and the correction form | |

Settings the file does not define are engine defaults in `backend/settings.py`
(vendor-name similarity 0.85, description match 0.6, price deviation above 25 % is high
severity) or environment settings (`OCR_MIN_CONFIDENCE`, default 70). Any other medium or high
finding, or an ERP check that could not run, sends the invoice to manual review.

`backend/prompts/prompts.yaml` and `backend/prompts/personas.yaml` hold the prompt templates and personas, kept
outside `config/` so the provided folder stays as supplied. Both folders are mounted read-only;
apply edits with `docker compose restart agent`.

---

## 9. Testing

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -c constraints.txt   # the provided file includes pytest

pytest tests/test_backend.py    # 90 unit tests (+1 that needs a database, see below)
pytest tests/test_frontend.py   # 6 dashboard tests (Streamlit AppTest, services faked)

# Against a running stack (docker compose up first); repeatable, creates its own invoices:
pytest tests/test_integration.py   # 5 tests: upload → audit → correction → re-validation → duplicate

# The PostgreSQL checkpointer against the stack's database:
CHECKPOINT_TEST_DB_PASSWORD=<AGENT_DB_PASSWORD> pytest tests/test_backend.py -k resumes
```

Unit tests cover parsing on the real sample documents, both validation agents, the
`rules.yml` mapping and policies, corrections, SQL routing, the RAG retry loop, the ragas
fallback and HTML escaping. Tests that OCR the scan need Tesseract installed locally and are
skipped otherwise.

`tests/fake_model_server.py` imitates the Groq chat API and a Hugging Face embedding endpoint
with deterministic responses, so the real provider classes and ragas can be exercised before
company models are configured. It is **for development only**, is not part of the stack, and
says nothing about the quality of a real model.

---

## 10. Design decisions and trade-offs

**Working within the provided requirements.** The file has no LiteLLM, no LangGraph
PostgreSQL saver, no pdfplumber, python-docx or language-detection package. So: model calls use
the provided LangChain integrations behind one in-process gateway (the role LiteLLM has in the
specification); a PostgreSQL checkpoint saver is implemented in
`backend/database.py` with the official table layout; PyMuPDF replaces
pdfplumber and also renders pages for OCR (so Poppler is not installed); DOCX files are read
with the standard library; language detection is built in. In production, LiteLLM or a
similar gateway would run as its own service so rate limits, cost tracking and credentials are
managed centrally.

**`constraints.txt`.** On Python 3.11, `langchain-aws` caps NumPy below 2, while the newest
pyarrow (pulled in by ragas → datasets) needs NumPy 2 at run time without declaring it, so with
the requirements alone `import ragas` fails. `pip install -r requirements.txt -c constraints.txt`
adds one constraint, `pyarrow<23`, without changing the provided file. Moving the base image
to Python 3.12 would also fix it; 3.11 was kept because the specification names it.

**Per-service installs from one file.** mock-erp installs only FastAPI, Uvicorn, Pydantic,
SQLAlchemy and psycopg; the dashboard only Streamlit, httpx and psycopg; the agent everything
except Streamlit and pytest. Each Dockerfile selects those lines from `requirements.txt`, so
the versions stay exactly as provided. Each image is built from the repository root (where
`requirements.txt` lives) and has its own allow-list ignore file next to its Dockerfile
(`<Dockerfile>.dockerignore`), so a build receives only the two requirement files and that
image's own code.

**Deterministic validation, models where language is the problem.** Whether to pay is decided
by rules that give the same result every time and can be explained line by line. Models are
used for translation, summaries, RAG, evaluation and one narrow matching task, so a model
mistake cannot approve an invoice. Amounts are parsed from the original text, not the
translation.

**Checksums, not filenames.** Duplicate detection uses SHA-256 of the content, so renamed
copies are recognised; a re-rendered copy (different bytes) is caught by the duplicate
invoice-number check.

**Polling instead of filesystem events.** inotify events are not reliably delivered through
Docker bind mounts on macOS and Windows.

**Which services scale horizontally.** `mock-erp` and `streamlit-ui` are stateless and can run
several replicas. The agent's API and RAG queries are stateless too, but the folder monitor is
a single consumer; scaling intake means replacing the folder with object storage plus a queue.
PostgreSQL scales vertically or with read replicas; Qdrant supports distributed mode; Redis
only holds caches.

**Restart policies do not fix start-up order.** App services use `restart: on-failure:5` and
wait with `depends_on: condition: service_healthy`. The agent also refuses to start, with a
clear log line, if any dependency is unreachable or the configuration is invalid.

**Object storage in production.** The bind-mounted `incoming/` folder is a development
convenience; production would use object storage with an event per new object.

**One `.env` for everything.** The specification asks for `env_file`; one file is simplest,
but every app container then receives every password. In production, use one secret set per
service.

---

## 11. Project structure

```
README.md  compose.yaml  .env.example  .gitignore  .gitattributes
requirements.txt                 provided, unchanged
constraints.txt                  one pip constraint (pyarrow<23), see section 10
config/rules.yml                 provided, unchanged
data/                            provided, unchanged: ERP_mockdata/*.json, sample_invoices/
incoming/                        monitored folder (bind mount)
backend/
  settings.py      settings (.env) and the rules.yml mapping
  database.py      data models, connection pool, audit schema + repository, LangGraph checkpointer
  llm.py           model gateway (Bedrock/Groq/Hugging Face), Redis caches, prompts; `python -m llm` checks models
  extraction.py    PDF/DOCX/image text extraction (PyMuPDF, Tesseract) and invoice parsing
  validation.py    ERP client, data validation and business validation agents, corrections
  workflow.py      folder monitor, language detection, translation, LangGraph audit workflow, reports
  rag.py           indexing (Qdrant), SQL answers, reflection (ragas), RAG graph
  main.py          FastAPI app for the agent: wiring, start-up checks, endpoints
  erp.py           mock ERP API (its own container)
  prompts/         prompt templates and personas (mounted read-only into the agent)
  db/              PostgreSQL first-start scripts: roles + schemas, ERP schema, ERP seed
  Dockerfile + Dockerfile.dockerignore            agent image
  Dockerfile.erp + Dockerfile.erp.dockerignore    mock ERP image
frontend/
  app.py           Streamlit dashboard: review queue, invoice detail, questions, intake
  .streamlit/config.toml           server binding and theme
  Dockerfile + Dockerfile.dockerignore
tests/
  test_backend.py      unit tests for the backend
  test_frontend.py     dashboard tests (Streamlit AppTest)
  test_integration.py  end-to-end tests against a running stack
  verify.sh            the six verification checks from the specification
  fake_model_server.py development-only model stub (see section 9)
  samples/             INV_ES_003.pdf and INV_DE_004.docx (see section 2)
```

---

## 12. What has and has not been verified

**Verified while building**, with the provided `requirements.txt` (plus `constraints.txt`)
installed by pip into a clean Python 3.11 environment:

* All three images **build with `docker compose build`** and run; each build context was checked
  to contain only that image's allow-listed files (a decoy `.env` never reached it).
* The `backend/db/` scripts, run in order on an empty PostgreSQL 16 cluster as the postgres
  entrypoint does, create the roles and schemas and load all ERP rows.
* Docker Hub was not reachable from the build environment, so the images were built on a locally
  assembled stand-in for `python:3.11.9-slim-bookworm` (Ubuntu root filesystem + CPython 3.11)
  instead of the official image.
* The built images were run together on a user-defined Docker network, configured as in
  `compose.yaml`: the dashboard reached the agent and the agent reached mock-erp by service
  name; PostgreSQL 16, Redis 7 and Qdrant 1.13.6 ran on the host in place of their official
  images. Inside the containers: the provided dataset processed end to end (including OCR and
  translation), corrections and re-validation, duplicates, uploads into the bind mount, the RAG
  pipeline with ragas reflection and the answer cache, recovery of a run that failed part-way,
  and persistence when every app container was destroyed and recreated.
* No secret value appears in any image layer (`docker history --no-trunc`); every image runs as
  an unprivileged user; editing application code rebuilds only the last layer.
* The ERP seed loads from the provided JSON; role permissions enforce the service boundary.
* Every dashboard page rendered in a headless browser; the agent starts and audits by rules with
  no models configured.

**Not verified:**

* **`docker compose up` itself**, with the official `postgres`, `qdrant`, `redis` and `python`
  images (not pullable from the build environment). `compose.yaml` passes
  `docker compose config`; health checks, the postgres init mount and named volumes are
  therefore untested in Docker. The image tags are pinned but were not checked against Docker Hub.
* **Image size.** The agent image measured 1.65 GB on the stand-in base, above the
  specification's ~1.5 GB guideline; most of it is the provided requirements (pyarrow, pandas,
  PyMuPDF, numpy). The official slim base is smaller, so the real image should be close to the
  guideline, but it has not been measured.
* **Real models.** Translation quality, summaries, RAG answers and ragas scores depend on the
  company models, which are not configured. The development stub only proves the integration.
* **The parser on unseen layouts.** The rules handle the provided dataset; other layouts may need
  new label patterns, and anything not parsed shows up as a missing field for the auditor.
* Observed Streamlit behaviour: on the first visit after the dashboard starts, a direct link to
  an invoice page shows a "Page not found" notice and then loads the right page; later visits
  do not. The page is served at `/invoice-detail` because `/invoice` lost the stylesheet when
  opened directly; neither root cause was established.



  ## Application Screenshots

### Dashboard
![AI Invoice Auditor Dashboard](assets/dashboard.png)

### Invoice Upload
![Invoice Upload](assets/invoice-upload.png)

### Processing Results
![Invoice Processing Results](assets/processing-results.png)
