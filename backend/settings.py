"""Configuration: environment settings and the provided config/rules.yml.
"""

from __future__ import annotations

import os
import yaml
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.engine import URL
from decimal import Decimal
from typing import Literal


# ============================================================================
# Runtime configuration, read from environment variables only.
#
# Secrets (database password, model credentials) arrive through the compose
# env_file at run time and never appear in source code or image layers. For a
# local run outside Docker, a .env file in the repository root is loaded too.
# ============================================================================

CHAT_PROVIDERS = ("bedrock", "groq")
EMBEDDING_PROVIDERS = ("bedrock", "huggingface")


class ConfigurationError(RuntimeError):
    pass


class Settings(BaseModel):
    # PostgreSQL (agent_svc role owns the audit and langgraph schemas)
    agent_db_host: str = "postgres"
    agent_db_port: int = 5432
    agent_db_name: str = Field(min_length=1)
    agent_db_user: str = Field(min_length=1)
    agent_db_password: str = Field(min_length=1)

    # Other services, addressed by compose service name on the container port
    erp_base_url: str = "http://mock-erp:8000"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "invoice_chunks"
    redis_url: str = "redis://redis:6379/0"

    # Filesystem
    incoming_dir: Path = Path("/data/incoming")
    config_dir: Path = Path("/app/config")      # the provided config/ folder (rules.yml)
    prompts_dir: Path = Path("/app/prompts")    # prompt templates and personas
    # Report files go to rules.yml > reporting.output_dir unless this overrides it.
    reports_dir: Path | None = None

    # Monitor and OCR
    monitor_enabled: bool = True
    monitor_poll_seconds: float = 5.0
    ocr_languages: str = "eng+deu+spa"
    ocr_min_confidence: float = 70.0  # mean Tesseract word confidence, 0..100

    # Chat models. Provider is one of CHAT_PROVIDERS; model IDs come from the
    # company documentation. Empty means "not configured".
    llm_provider: str = ""
    llm_translation_model: str = ""
    llm_rag_model: str = ""
    llm_reasoning_model: str = ""
    llm_api_base: str = ""   # optional endpoint override (Groq base URL, Bedrock endpoint URL)
    llm_api_key: str = ""    # Groq API key; Bedrock uses the standard AWS_* variables
    aws_region: str = ""

    # Embeddings. Provider is one of EMBEDDING_PROVIDERS.
    embedding_provider: str = ""
    embedding_model: str = ""     # Bedrock model ID, or Hugging Face model / endpoint URL
    embedding_api_base: str = ""  # optional Hugging Face Inference Endpoint URL
    embedding_api_key: str = ""   # Hugging Face token

    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    embedding_batch_size: int = 16

    llm_cache_ttl_seconds: int = 7 * 24 * 3600
    rag_answer_cache_ttl_seconds: int = 3600
    log_level: str = "INFO"

    @property
    def db_url(self) -> URL:
        return URL.create("postgresql+psycopg", username=self.agent_db_user, password=self.agent_db_password,
                          host=self.agent_db_host, port=self.agent_db_port, database=self.agent_db_name)

    @property
    def checkpoint_db_url(self) -> URL:
        return self.db_url.update_query_dict({"options": "-c search_path=langgraph"})


def _from_environment() -> dict[str, str]:
    # An empty variable counts as unset, so an empty model setting means "not configured".
    values = {name: os.environ[name.upper()] for name in Settings.model_fields if os.environ.get(name.upper(), "").strip()}
    if "aws_region" not in values:
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        if region:
            values["aws_region"] = region
    return values


def _load_local_env_file() -> None:
    """For runs outside Docker only: load the nearest .env above this file, if any.
    In containers there is none; settings arrive through compose's env_file."""
    for folder in Path(__file__).resolve().parents:
        if (folder / ".env").is_file():
            load_dotenv(folder / ".env", override=False)
            return


@lru_cache
def get_settings() -> Settings:
    _load_local_env_file()
    try:
        settings = Settings.model_validate(_from_environment())
    except ValidationError as exc:
        missing = ", ".join(str(error["loc"][0]).upper() for error in exc.errors())
        raise ConfigurationError(f"Invalid or missing settings: {missing}") from exc
    if settings.llm_provider and settings.llm_provider not in CHAT_PROVIDERS:
        raise ConfigurationError(f"LLM_PROVIDER must be one of {', '.join(CHAT_PROVIDERS)} (got '{settings.llm_provider}').")
    if settings.embedding_provider and settings.embedding_provider not in EMBEDDING_PROVIDERS:
        raise ConfigurationError(f"EMBEDDING_PROVIDER must be one of {', '.join(EMBEDDING_PROVIDERS)} (got '{settings.embedding_provider}').")
    return settings


# ============================================================================
# Reads the provided config/rules.yml and maps it onto the engine's rule model.
#
# rules.yml is used exactly as supplied. Its field names follow the invoice
# vocabulary (invoice_no, qty, total); the engine's names are mapped below.
# Values the file does not define are engine defaults, listed in ENGINE_DEFAULTS.
# ============================================================================

RULES_FILE = "rules.yml"

# rules.yml field name -> engine field name
HEADER_FIELD_MAP = {
    "invoice_no": "invoice_number",
    "invoice_date": "invoice_date",
    # Invoices identify the vendor by name; the vendor ID is resolved through the PO in the ERP.
    "vendor_id": "vendor_name",
    "currency": "currency",
    "total_amount": "total_amount",
    "subtotal": "subtotal_amount",
    "tax_amount": "tax_amount",
    "po_number": "po_number",
}
LINE_FIELD_MAP = {"item_code": "item_code", "description": "description", "qty": "quantity",
                  "unit_price": "unit_price", "total": "line_total"}

# Settings the engine needs that rules.yml does not define.
ENGINE_DEFAULTS = {
    "vendor_name_similarity": 0.85,       # normalised name similarity for vendor match
    "description_match_similarity": 0.6,  # used when an invoice line has no item code
    "high_severity_price_deviation_pct": Decimal("25"),
}

Action = Literal["approve", "flag", "manual_review", "reject"]


class RequiredFields(BaseModel):
    header: list[str]
    line_item: list[str]


class ArithmeticRules(BaseModel):
    line_total_tolerance_pct: Decimal
    subtotal_tolerance_pct: Decimal
    tax_tolerance_pct: Decimal
    total_tolerance_pct: Decimal


class ErpTolerances(BaseModel):
    unit_price_pct: Decimal
    quantity_pct: Decimal
    tax_rate_pct: Decimal
    vendor_name_similarity: float
    description_match_similarity: float
    high_severity_price_deviation_pct: Decimal


class DateRules(BaseModel):
    accepted_formats: list[str]
    max_future_days: int
    stale_after_days: int


class QualityRules(BaseModel):
    min_ocr_confidence: float
    min_translation_confidence: float  # rules.yml: auto_approve_confidence_threshold


class Policies(BaseModel):
    missing_field: Action
    total_mismatch: Action
    invalid_currency: Action


class ReportingRules(BaseModel):
    output_dir: str
    include_translation_confidence: bool = True
    include_discrepancy_summary: bool = True


class Rules(BaseModel):
    required_fields: RequiredFields
    field_types: dict[str, str] = Field(default_factory=dict)  # engine field name -> str | date | float
    accepted_currencies: list[str]
    currency_symbols: dict[str, str]
    arithmetic: ArithmeticRules
    erp_tolerances: ErpTolerances
    dates: DateRules
    quality: QualityRules
    policies: Policies
    reporting: ReportingRules


def _map_fields(names: list[str], mapping: dict[str, str], section: str) -> list[str]:
    unknown = [name for name in names if name not in mapping]
    if unknown:
        raise ValueError(f"rules.yml required_fields.{section} has unknown field(s): {', '.join(unknown)}")
    return [mapping[name] for name in names]


def _pct(value: object) -> Decimal:
    return Decimal(str(value))


def from_rules_yml(raw: dict, *, ocr_min_confidence: float) -> Rules:
    tolerances = raw["tolerances"]
    policies = raw.get("validation_policies", {})
    dates = raw.get("date_validation", {})
    math_tolerance = _pct(tolerances["line_item_math_tolerance_percent"])
    tax_tolerance = _pct(tolerances["tax_difference_percent"])
    all_fields = {**HEADER_FIELD_MAP, **LINE_FIELD_MAP}
    return Rules(
        required_fields=RequiredFields(
            header=_map_fields(raw["required_fields"]["header"], HEADER_FIELD_MAP, "header"),
            line_item=_map_fields(raw["required_fields"]["line_item"], LINE_FIELD_MAP, "line_item"),
        ),
        field_types={all_fields[name]: kind for name, kind in raw.get("data_types", {}).items() if name in all_fields},
        accepted_currencies=[code.upper() for code in raw["accepted_currencies"]],
        currency_symbols=raw.get("currency_symbol_map", {}),
        arithmetic=ArithmeticRules(
            line_total_tolerance_pct=math_tolerance, subtotal_tolerance_pct=math_tolerance,
            total_tolerance_pct=math_tolerance, tax_tolerance_pct=tax_tolerance,
        ),
        erp_tolerances=ErpTolerances(
            unit_price_pct=_pct(tolerances["price_difference_percent"]),
            quantity_pct=_pct(tolerances["quantity_difference_percent"]),
            tax_rate_pct=tax_tolerance,
            vendor_name_similarity=ENGINE_DEFAULTS["vendor_name_similarity"],
            description_match_similarity=ENGINE_DEFAULTS["description_match_similarity"],
            high_severity_price_deviation_pct=ENGINE_DEFAULTS["high_severity_price_deviation_pct"],
        ),
        dates=DateRules(
            accepted_formats=dates.get("accepted_formats", []),
            max_future_days=int(dates.get("max_future_days", 7)),
            stale_after_days=int(dates.get("stale_invoice_days", 365)),
        ),
        quality=QualityRules(
            min_ocr_confidence=ocr_min_confidence,
            min_translation_confidence=float(policies.get("auto_approve_confidence_threshold", 0.95)),
        ),
        policies=Policies(
            missing_field=policies.get("missing_field_action", "flag"),
            total_mismatch=policies.get("total_mismatch_action", "manual_review"),
            invalid_currency=policies.get("invalid_currency_action", "reject"),
        ),
        reporting=ReportingRules(**raw.get("reporting", {"output_dir": "./outputs/reports"})),
    )


def load_rules(path: Path, *, ocr_min_confidence: float = 70.0) -> Rules:
    with path.open(encoding="utf-8") as handle:
        return from_rules_yml(yaml.safe_load(handle), ocr_min_confidence=ocr_min_confidence)


@lru_cache
def get_rules() -> Rules:
    settings = get_settings()
    return load_rules(settings.config_dir / RULES_FILE, ocr_min_confidence=settings.ocr_min_confidence)


def reports_dir() -> Path:
    """rules.yml > reporting.output_dir, relative to the working directory, unless REPORTS_DIR overrides it."""
    settings = get_settings()
    return settings.reports_dir or Path(get_rules().reporting.output_dir).resolve()
