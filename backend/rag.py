"""RAG agents: indexing, SQL answers for structured questions, reflection (ragas) and the RAG LangGraph.
"""

from __future__ import annotations

import logging
import threading
import uuid
import re
import math
import os
from dataclasses import dataclass
from typing import Any, TypedDict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models
from langgraph.graph import END, START, StateGraph
from database import AuditRepository
from llm import Cache, LlmGateway, ModelCallError, ModelNotConfiguredError, ModelRole, cache_key, messages
from settings import Settings


# ============================================================================
# Indexing Agent: builds the Qdrant index from text stored in PostgreSQL.
#
# Qdrant is a derived store. Every vector is produced from text already
# persisted in the audit schema (extracted/translated invoice text and the
# latest report), so losing the Qdrant volume means re-chunk, re-embed and
# repopulate, never data loss and never another OCR pass.
# ============================================================================

logger = logging.getLogger(__name__)

CHUNK_CHARS = 900
CHUNK_OVERLAP_CHARS = 150
_POINT_NAMESPACE = uuid.UUID("6f1c2a9e-1d6b-4c43-9a43-8a1f3f0c2b11")


@dataclass(frozen=True)
class Chunk:
    text: str
    source_type: str  # invoice | report
    index: int


def chunk_text(text: str, *, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Splits text into overlapping chunks, preferring paragraph, then line, then word boundaries."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", " ", ""])
    cleaned = "\n".join(line for line in text.splitlines() if line.strip())
    return splitter.split_text(cleaned)


def report_text(report: dict[str, Any]) -> str:
    """Renders a validation report as plain prose for retrieval."""
    invoice = report.get("invoice", {})
    lines = [
        f"Audit report for invoice {invoice.get('invoice_number') or '(no number)'} from {invoice.get('vendor_name') or '(unknown vendor)'}, "
        f"PO {invoice.get('po_number') or '(none)'}, run {report['run']['number']} ({report['run']['trigger']}).",
        f"Recommendation: {report['recommendation']}. Validation status: {report['validation_status']}.",
        f"Total {invoice.get('total_amount')} {invoice.get('currency') or ''}, dated {invoice.get('invoice_date')}.",
        f"Summary: {report['summary']}",
    ]
    lines += [f"Discrepancy ({d['severity']}): {d['message']}" for d in report.get("discrepancies", [])]
    if report.get("missing_fields"):
        lines.append("Missing fields: " + ", ".join(report["missing_fields"]))
    lines += [f"Note: {note}" for note in report.get("notes", [])]
    lines += [f"Auditor correction: {c['field_name']} changed from {c.get('original_value')} to {c['corrected_value']} by {c['corrected_by']}."
              for c in report.get("corrections_applied", [])]
    language = report.get("language", {})
    lines.append(f"Source language {language.get('source_language')}, translation {language.get('translation_status')}, "
                 f"confidence {language.get('translation_confidence')}.")
    return "\n".join(lines)


class VectorIndex:
    def __init__(self, client: QdrantClient, collection: str, gateway: LlmGateway, repository: AuditRepository) -> None:
        self._client = client
        self._collection = collection
        self._gateway = gateway
        self._repository = repository
        self._lock = threading.Lock()

    # ------------------------------------------------------------- collection
    def ping(self) -> None:
        self._client.get_collections()

    def point_count(self) -> int:
        if not self._client.collection_exists(self._collection):
            return 0
        return self._client.count(self._collection, exact=True).count

    def _ensure_collection(self, dimension: int) -> None:
        if self._client.collection_exists(self._collection):
            existing = self._client.get_collection(self._collection).config.params.vectors.size
            if existing != dimension:
                raise RuntimeError(
                    f"Collection '{self._collection}' has vector size {existing} but the embedding model returns {dimension}. "
                    "Rebuild the index (POST /index/rebuild) after changing the embedding model."
                )
            return
        self._client.create_collection(
            self._collection, vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
        for field in ("invoice_id", "source_type", "vendor", "language"):
            self._client.create_payload_index(self._collection, field, models.PayloadSchemaType.KEYWORD)

    # --------------------------------------------------------------- indexing
    def index_invoice(self, invoice_id: str) -> int:
        source = self._repository.indexing_source(invoice_id)
        if source is None or source["run"] is None:
            return 0
        chunks = self._chunks(source)
        header = (f"Invoice {source['invoice_number'] or '(no number)'} | Vendor {source['vendor_name'] or '(unknown)'} | "
                  f"PO {source['po_number'] or '(none)'}")
        texts = [f"{header}\n{chunk.text}" for chunk in chunks]
        vectors = self._gateway.embed(texts)

        with self._lock:
            self._ensure_collection(len(vectors[0]))
            self._client.delete(self._collection, points_selector=models.FilterSelector(filter=_invoice_filter(invoice_id)), wait=True)
            self._client.upsert(self._collection, wait=True, points=[
                models.PointStruct(
                    id=str(uuid.uuid5(_POINT_NAMESPACE, f"{invoice_id}:{chunk.source_type}:{chunk.index}")),
                    vector=vector,
                    payload={
                        "invoice_id": invoice_id,
                        "invoice_number": source["invoice_number"],
                        "chunk_text": text,
                        "source_type": chunk.source_type,
                        "vendor": source["vendor_name"],
                        "language": source["source_language"],
                        "run_number": source["run"]["run_number"],
                        "chunk_index": chunk.index,
                    },
                )
                for chunk, text, vector in zip(chunks, texts, vectors)
            ])
        self._repository.mark_indexed(invoice_id)
        return len(chunks)

    def rebuild(self) -> dict[str, int]:
        """Drops the collection and rebuilds it entirely from PostgreSQL."""
        with self._lock:
            if self._client.collection_exists(self._collection):
                self._client.delete_collection(self._collection)
        indexed, failed = 0, 0
        for invoice_id in self._repository.invoices_to_index(only_unindexed=False):
            try:
                self.index_invoice(invoice_id)
                indexed += 1
            except Exception as exc:  # keep going; one bad invoice must not block the rest
                failed += 1
                logger.error("Re-indexing %s failed: %s", invoice_id, exc)
        return {"indexed": indexed, "failed": failed}

    @staticmethod
    def _chunks(source: dict[str, Any]) -> list[Chunk]:
        invoice_text = source["translated_text"] or source["raw_extracted_text"] or ""
        chunks = [Chunk(text=text, source_type="invoice", index=i) for i, text in enumerate(chunk_text(invoice_text))]
        report = source["run"]["report"]
        chunks += [Chunk(text=text, source_type="report", index=i) for i, text in enumerate(chunk_text(report_text(report)))]
        return chunks

    # -------------------------------------------------------------- retrieval
    def search(self, vector: list[float], *, limit: int, invoice_id: str | None = None, vendor: str | None = None) -> list[dict[str, Any]]:
        if not self._client.collection_exists(self._collection):
            return []
        conditions = []
        if invoice_id:
            conditions.append(models.FieldCondition(key="invoice_id", match=models.MatchValue(value=invoice_id)))
        if vendor:
            conditions.append(models.FieldCondition(key="vendor", match=models.MatchValue(value=vendor)))
        response = self._client.query_points(
            self._collection, query=vector, limit=limit, with_payload=True,
            query_filter=models.Filter(must=conditions) if conditions else None,
        )
        return [{"score": point.score, **point.payload} for point in response.points]


def _invoice_filter(invoice_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="invoice_id", match=models.MatchValue(value=invoice_id))])


# ============================================================================
# Answers structured questions (counts, lists, totals) directly with SQL.
#
# Only open-ended questions need retrieval and generation. A question like
# "how many invoices were rejected?" has an exact answer in typed columns, so
# it is answered from PostgreSQL without touching Qdrant or a model.
# ============================================================================

_OPEN_ENDED = re.compile(r"\b(why|explain|reason|what happened|describe)\b", re.IGNORECASE)
# Deliberately narrow: only clearly structured questions bypass retrieval.
_COUNT = re.compile(r"\bhow many\b(?:\s+[\w-]+){0,2}\s+invoices?\b|\bnumber of invoices\b", re.IGNORECASE)
_LIST = re.compile(r"^\s*(?:please\s+)?(?:list|show(?:\s+me)?)\b(?:\s+[\w-]+){0,3}\s+invoices\b|\bwhich invoices\b", re.IGNORECASE)
_TOTAL = re.compile(r"\b(?:total|sum)\b(?:\s+[\w-]+){0,3}\s+(?:amount|value|spend|spent|invoiced|billed)\b", re.IGNORECASE)
_VENDOR = re.compile(r"\b(?:from|by|for|of)\s+(?:vendor\s+)?(?P<name>[^?]+?)(?:\?|$|\s+(?:that|which|were|was|are|is|in|with)\b)", re.IGNORECASE)
_NOT_VENDOR_WORDS = {
    "all", "each", "every", "the", "a", "an", "invoice", "invoices", "vendor", "vendors", "approved", "approve",
    "rejected", "reject", "review", "flagged", "manual", "manual-review", "pending",
}
_RECOMMENDATIONS = (
    (re.compile(r"\breject", re.IGNORECASE), "reject"),
    (re.compile(r"\bapprov", re.IGNORECASE), "approve"),
    (re.compile(r"\b(review|flagged|manual)", re.IGNORECASE), "review"),
)


@dataclass(frozen=True)
class StructuredAnswer:
    answer: str
    query_name: str
    rows: list[dict[str, Any]]


def _recommendation(question: str) -> str | None:
    return next((value for pattern, value in _RECOMMENDATIONS if pattern.search(question)), None)


def _vendor(question: str, repository: AuditRepository) -> tuple[bool, str | None]:
    """Returns (vendor_mentioned, matched_vendor_name)."""
    match = _VENDOR.search(question)
    if not match:
        return False, None
    words = [word for word in match.group("name").strip(" .'\"").split() if word.lower().strip(",") not in _NOT_VENDOR_WORDS]
    if not words:
        return False, None
    phrase = " ".join(words)
    rows = repository.query(
        "SELECT DISTINCT vendor_name FROM audit.invoice_overview WHERE vendor_name ILIKE %s ORDER BY vendor_name",
        (f"%{phrase}%",),
    )
    return True, rows[0]["vendor_name"] if len(rows) == 1 else None


def try_structured_answer(question: str, repository: AuditRepository) -> StructuredAnswer | None:
    if _OPEN_ENDED.search(question):
        return None
    is_count, is_list, is_total = bool(_COUNT.search(question)), bool(_LIST.search(question)), bool(_TOTAL.search(question))
    if not (is_count or is_list or is_total):
        return None
    vendor_mentioned, vendor = _vendor(question, repository)
    if vendor_mentioned and vendor is None:
        return None  # an unknown or ambiguous vendor name is better handled by retrieval
    recommendation = _recommendation(question)

    conditions, params = ["latest_run_number IS NOT NULL"], []
    if vendor:
        conditions.append("vendor_name = %s")
        params.append(vendor)
    if recommendation:
        conditions.append("recommendation = %s")
        params.append(recommendation)
    where = " AND ".join(conditions)
    scope = " ".join(filter(None, [
        {"approve": "approved", "reject": "rejected", "review": "manual-review"}.get(recommendation or ""),
        "invoices", f"from {vendor}" if vendor else None,
    ]))

    if is_total:
        rows = repository.query(
            f"SELECT currency, count(*) AS invoices, sum(total_amount) AS total FROM audit.invoice_overview WHERE {where} "
            "GROUP BY currency ORDER BY currency", tuple(params))
        if not rows:
            return StructuredAnswer(f"There are no {scope}.", "total_by_currency", [])
        parts = [f"{row['total']} {row['currency'] or '(no currency)'} across {row['invoices']} invoice(s)" for row in rows]
        return StructuredAnswer(f"Total amount of {scope}: " + "; ".join(parts) + ".", "total_by_currency", rows)

    rows = repository.query(
        f"SELECT invoice_number, vendor_name, invoice_date, total_amount, currency, recommendation FROM audit.invoice_overview "
        f"WHERE {where} ORDER BY invoice_date NULLS LAST, invoice_number", tuple(params))
    if is_count and not is_list:
        verb = "is" if len(rows) == 1 else "are"
        return StructuredAnswer(f"There {verb} {len(rows)} {_singular(scope) if len(rows) == 1 else scope}.", "count", rows)
    if not rows:
        return StructuredAnswer(f"There are no {scope}.", "list", [])
    lines = [f"- {row['invoice_number'] or '(no number)'} · {row['vendor_name']} · {row['total_amount']} {row['currency'] or ''} · {row['recommendation']}"
             for row in rows]
    return StructuredAnswer(f"{len(rows)} {_singular(scope) if len(rows) == 1 else scope}:\n" + "\n".join(lines), "list", rows)


def _singular(scope: str) -> str:
    return scope.replace("invoices", "invoice", 1)


# ============================================================================
# Reflection Agent: scores an answer with the RAG triad.
#
# Primary evaluator: ragas (from the provided requirements)
#     context relevance -> ContextRelevance
#     groundedness      -> ResponseGroundedness
#     answer relevance  -> ResponseRelevancy (uses the embedding model)
# If ragas fails or returns no score, a single LLM-judge prompt is used instead,
# so a question always gets an evaluated answer. The result says which ran.
# ============================================================================

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry from inside the company network


TRIAD = ("answer_relevance", "groundedness", "context_relevance")


@dataclass(frozen=True)
class Evaluation:
    scores: dict[str, float]  # the three triad scores plus "average", each 0..1
    feedback: str             # what to improve, used to rewrite the next search
    evaluator: str            # ragas | llm-judge | none


def _clamp(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(number) else min(max(number, 0.0), 1.0)


def _with_average(scores: dict[str, float]) -> dict[str, float]:
    return {**scores, "average": round(sum(scores[name] for name in TRIAD) / len(TRIAD), 3)}


class TriadEvaluator:
    def __init__(self, gateway: LlmGateway, *, timeout_seconds: float = 60.0) -> None:
        self._gateway = gateway
        self._timeout = timeout_seconds
        self._ragas_metrics = None

    def evaluate(self, question: str, contexts: list[str], answer: str) -> Evaluation:
        try:
            return self._evaluate_with_ragas(question, contexts, answer)
        except Exception as exc:
            logger.warning("ragas evaluation failed, using the LLM judge instead: %s", exc)
        try:
            return self._evaluate_with_judge(question, "\n\n".join(contexts), answer)
        except (ModelCallError, ModelNotConfiguredError) as exc:
            logger.warning("LLM judge failed: %s", exc)
            return Evaluation(scores=_with_average(dict.fromkeys(TRIAD, 0.0)), feedback=f"evaluation failed: {exc}", evaluator="none")

    # ------------------------------------------------------------------ ragas
    def _metrics(self):
        if self._ragas_metrics is None:
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper
            from ragas.metrics import ContextRelevance, ResponseGroundedness, ResponseRelevancy
            from ragas.run_config import RunConfig

            run_config = RunConfig(timeout=int(self._timeout), max_retries=1, max_wait=5)
            # ragas changes the temperature of the model it is given, so it gets its own instance.
            llm = LangchainLLMWrapper(self._gateway.chat_model(ModelRole.REASONING, shared=False), run_config=run_config)
            embeddings = LangchainEmbeddingsWrapper(self._gateway.embeddings(), run_config=run_config)
            self._ragas_metrics = {
                "context_relevance": ContextRelevance(llm=llm),
                "groundedness": ResponseGroundedness(llm=llm),
                "answer_relevance": ResponseRelevancy(llm=llm, embeddings=embeddings, strictness=1),
            }
        return self._ragas_metrics

    def _evaluate_with_ragas(self, question: str, contexts: list[str], answer: str) -> Evaluation:
        from ragas import SingleTurnSample

        sample = SingleTurnSample(user_input=question, retrieved_contexts=contexts, response=answer)
        scores = {}
        for name, metric in self._metrics().items():
            value = metric.single_turn_score(sample)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                raise ModelCallError(f"ragas returned no score for {name}")
            scores[name] = _clamp(value)
        weakest = min(TRIAD, key=lambda name: scores[name])
        feedback = f"{weakest.replace('_', ' ')} was lowest ({scores[weakest]:.2f}); look for evidence that answers the question directly."
        return Evaluation(scores=_with_average(scores), feedback=feedback, evaluator="ragas")

    # -------------------------------------------------------------- LLM judge
    def _evaluate_with_judge(self, question: str, context: str, answer: str) -> Evaluation:
        verdict = self._gateway.complete_json(ModelRole.REASONING, messages(
            "judge", "rag_judge", question=question, context=context, answer=answer), max_tokens=300)
        scores = {name: _clamp(verdict.get(name)) for name in TRIAD}
        return Evaluation(scores=_with_average(scores), feedback=str(verdict.get("feedback", "")), evaluator="llm-judge")


# ============================================================================
# RAG question answering as a LangGraph state machine.
#
#     retrieve -> augment -> generate -> reflect --(avg score > threshold)--> done
#        ^                                  |
#        +------------- rewrite <-----------+ (otherwise, up to max_retries times)
#
# Retrieval Agent:     embeds the query and searches Qdrant, optionally filtered to one invoice.
# Augmentation Agent:  reranks candidates (vector score + term overlap) and assembles context.
# Generation Agent:    answers with the RAG model through the gateway (LangChain, in-process).
# Reflection Agent:    scores the answer with the RAG triad (answer relevance, groundedness,
#                      context relevance) using ragas. Below the threshold, the query is rewritten
#                      using the evaluator's feedback and retrieval runs again with a wider net.
#
# Answers that pass are cached in Redis, keyed by the question, its filters and
# the size of the index, so a repeated question does not call any model.
# ============================================================================


ACCEPT_THRESHOLD = 0.7
MAX_RETRIES = 3
INITIAL_TOP_K = 5
TOP_K_STEP = 3
CANDIDATE_MULTIPLIER = 3
MAX_CONTEXT_CHARS = 9000
_WORD = re.compile(r"[a-z0-9][a-z0-9\-]+", re.IGNORECASE)
_STOPWORDS = {"the", "and", "for", "was", "were", "are", "what", "which", "why", "how", "this", "that", "with", "from", "invoice", "invoices", "did", "does", "any"}
_REPORT_INTENT = re.compile(r"\b(why|flag|flagged|reject|rejected|review|discrepanc|issue|problem|mismatch|recommend)", re.IGNORECASE)


class RagState(TypedDict, total=False):
    question: str
    search_query: str
    invoice_id: str | None
    vendor: str | None
    attempt: int
    top_k: int
    candidates: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    context: str
    answer: str
    scores: dict[str, float]
    feedback: str
    best: dict[str, Any]
    attempts: list[dict[str, Any]]


def _terms(text: str) -> set[str]:
    return {word.lower() for word in _WORD.findall(text) if word.lower() not in _STOPWORDS}


def rerank(question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    query_terms = _terms(question)
    wants_report = bool(_REPORT_INTENT.search(question))
    seen: set[str] = set()
    ranked = []
    for candidate in candidates:
        text = candidate["chunk_text"]
        if text in seen:
            continue
        seen.add(text)
        overlap = len(query_terms & _terms(text)) / len(query_terms) if query_terms else 0.0
        score = 0.7 * candidate["score"] + 0.3 * overlap
        if wants_report and candidate["source_type"] == "report":
            score += 0.1
        ranked.append({**candidate, "rerank_score": round(score, 4)})
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_k]


def build_context(chunks: list[dict[str, Any]]) -> str:
    parts, length = [], 0
    for number, chunk in enumerate(chunks, start=1):
        block = f"[{number}] {chunk['source_type']} text, invoice {chunk.get('invoice_number') or '(no number)'}:\n{chunk['chunk_text']}"
        if length + len(block) > MAX_CONTEXT_CHARS:
            break
        parts.append(block)
        length += len(block)
    return "\n\n".join(parts)


class RagPipeline:
    def __init__(self, settings: Settings, gateway: LlmGateway, index: VectorIndex, cache: Cache, repository: AuditRepository,
                 evaluator: TriadEvaluator) -> None:
        self._settings = settings
        self._evaluator = evaluator
        self._gateway = gateway
        self._index = index
        self._cache = cache
        self._repository = repository
        self.graph = self._build()

    # ------------------------------------------------------------------ entry
    def ask(self, question: str, *, invoice_id: str | None = None, vendor: str | None = None) -> dict[str, Any]:
        question = question.strip()
        if not invoice_id and not vendor:
            structured = try_structured_answer(question, self._repository)
            if structured is not None:
                return {"answer": structured.answer, "route": "sql", "accepted": True, "cached": False,
                        "query_name": structured.query_name, "sources": [], "scores": None, "attempts": []}

        missing = [name for name, ok in (("RAG model", self._gateway.is_configured(ModelRole.RAG)),
                                         ("reasoning model", self._gateway.is_configured(ModelRole.REASONING)),
                                         ("embedding model", self._gateway.embeddings_configured)) if not ok]
        if missing:
            raise ModelNotConfiguredError(f"Natural-language questions need: {', '.join(missing)}. Configure them in .env.")

        key = cache_key("rag", question.lower(), invoice_id, vendor, self._index.point_count())
        if (cached := self._cache.get_json(key)) is not None:
            return {**cached, "cached": True}

        final = self.graph.invoke({"question": question, "search_query": question, "invoice_id": invoice_id,
                                   "vendor": vendor, "attempt": 1, "top_k": INITIAL_TOP_K, "attempts": []})
        best = final["best"]
        result = {
            "answer": best["answer"], "route": "rag", "accepted": best["accepted"], "cached": False,
            "scores": best["scores"], "sources": best["sources"], "attempts": final["attempts"],
        }
        if best["accepted"]:
            self._cache.set_json(key, result, self._settings.rag_answer_cache_ttl_seconds)
        return result

    # ------------------------------------------------------------------ graph
    def _build(self):
        graph = StateGraph(RagState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("augment", self._augment)
        graph.add_node("generate", self._generate)
        graph.add_node("reflect", self._reflect)
        graph.add_node("rewrite", self._rewrite)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "augment")
        graph.add_conditional_edges("augment", lambda s: "generate" if s["chunks"] else "nothing_found", {"generate": "generate", "nothing_found": END})
        graph.add_edge("generate", "reflect")
        graph.add_conditional_edges("reflect", self._route_after_reflection, {"done": END, "retry": "rewrite"})
        graph.add_edge("rewrite", "retrieve")
        return graph.compile()

    def _retrieve(self, state: RagState) -> RagState:
        vector = self._gateway.embed([state["search_query"]])[0]
        candidates = self._index.search(vector, limit=state["top_k"] * CANDIDATE_MULTIPLIER,
                                        invoice_id=state.get("invoice_id"), vendor=state.get("vendor"))
        return {"candidates": candidates}

    def _augment(self, state: RagState) -> RagState:
        chunks = rerank(state["question"], state["candidates"], state["top_k"])
        update: RagState = {"chunks": chunks, "context": build_context(chunks)}
        if not chunks and not state.get("best"):
            update["best"] = {"answer": "No processed invoices are indexed for this question yet.", "accepted": False,
                              "scores": None, "sources": []}
        return update

    def _generate(self, state: RagState) -> RagState:
        answer = self._gateway.complete(ModelRole.RAG, messages("rag_assistant", "rag_answer",
                                                               context=state["context"], question=state["question"]), max_tokens=700)
        return {"answer": answer.strip()}

    def _reflect(self, state: RagState) -> RagState:
        evaluation = self._evaluator.evaluate(state["question"], [c["chunk_text"] for c in state["chunks"]], state["answer"])
        scores = evaluation.scores
        accepted = scores["average"] > ACCEPT_THRESHOLD
        sources = [{"invoice_id": c["invoice_id"], "invoice_number": c.get("invoice_number"), "source_type": c["source_type"],
                    "score": c["rerank_score"], "excerpt": c["chunk_text"][:400]} for c in state["chunks"]]
        attempt_record = {"attempt": state["attempt"], "query": state["search_query"], "top_k": state["top_k"],
                          "scores": scores, "feedback": evaluation.feedback, "evaluator": evaluation.evaluator}
        candidate = {"answer": state["answer"], "accepted": accepted, "scores": scores, "sources": sources}
        best = state.get("best")
        if not best or best.get("scores") is None or scores["average"] > best["scores"]["average"]:
            best = candidate
        return {"scores": scores, "feedback": evaluation.feedback, "best": best,
                "attempts": state["attempts"] + [attempt_record]}

    def _route_after_reflection(self, state: RagState) -> str:
        if state["scores"]["average"] > ACCEPT_THRESHOLD or state["attempt"] > MAX_RETRIES:
            return "done"
        return "retry"

    def _rewrite(self, state: RagState) -> RagState:
        try:
            query = self._gateway.complete(ModelRole.REASONING, messages(
                "query_rewriter", "rag_rewrite", question=state["question"], feedback=state.get("feedback", "")), max_tokens=80).strip()
        except (ModelCallError, ModelNotConfiguredError) as exc:
            logger.warning("Query rewrite failed, reusing the question: %s", exc)
            query = state["question"]
        return {"search_query": query or state["question"], "attempt": state["attempt"] + 1, "top_k": state["top_k"] + TOP_K_STEP}
