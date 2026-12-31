"""Model access: the LangChain gateway for chat and embeddings, Redis caches, and prompt templates.

Run `python -m llm` to check that every configured model answers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import redis
import warnings
import re
import yaml
import os
import sys
import time
from typing import Any
from langchain_core.caches import BaseCache, RETURN_VAL_TYPE
from langchain_core.load import dumpd, load
from dataclasses import dataclass
from enum import StrEnum
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from functools import lru_cache
from string import Template
from settings import Settings, get_settings


# ============================================================================
# Redis-backed cache for values that can always be recomputed.
#
# Everything stored here has an expiry and a durable source elsewhere. If Redis
# is flushed or briefly unavailable the system becomes slower, never wrong, so
# runtime cache errors are logged and treated as misses.
# ============================================================================

logger = logging.getLogger(__name__)


def cache_key(namespace: str, *parts: object) -> str:
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


class Cache:
    def __init__(self, url: str) -> None:
        self._client = redis.Redis.from_url(url, socket_connect_timeout=3, socket_timeout=3, decode_responses=True)

    @property
    def client(self) -> redis.Redis:
        return self._client

    def ping(self) -> None:
        self._client.ping()

    def get_json(self, key: str) -> Any | None:
        try:
            raw = self._client.get(key)
        except redis.RedisError as exc:
            logger.warning("Cache read failed for %s: %s", key, exc)
            return None
        return None if raw is None else json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        try:
            self._client.set(key, json.dumps(value, default=str), ex=ttl_seconds)
        except redis.RedisError as exc:
            logger.warning("Cache write failed for %s: %s", key, exc)


# ============================================================================
# LangChain LLM cache stored in Redis under llm:{sha256(model settings + prompt)}.
#
# Attached to every chat model the gateway builds, so identical prompts from the
# agent and from the ragas evaluator are answered from Redis without calling
# the model. Like every Redis entry here it expires and is safe to lose.
# ============================================================================



class RedisLlmCache(BaseCache):
    def __init__(self, client: redis.Redis, ttl_seconds: int) -> None:
        self._client = client
        self._ttl = ttl_seconds

    @staticmethod
    def key(prompt: str, llm_string: str) -> str:
        return "llm:" + hashlib.sha256(f"{llm_string}\n{prompt}".encode("utf-8")).hexdigest()

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        try:
            raw = self._client.get(self.key(prompt, llm_string))
        except redis.RedisError as exc:
            logger.warning("LLM cache read failed: %s", exc)
            return None
        if raw is None:
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # langchain_core.load is marked beta
                return [load(item) for item in json.loads(raw)]
        except Exception as exc:  # an unreadable entry is treated as a miss
            logger.warning("Discarding unreadable LLM cache entry: %s", exc)
            return None

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        try:
            payload = json.dumps([dumpd(generation) for generation in return_val])
            self._client.set(self.key(prompt, llm_string), payload, ex=self._ttl)
        except (redis.RedisError, TypeError, ValueError) as exc:
            logger.warning("LLM cache write failed: %s", exc)

    def clear(self, **kwargs: Any) -> None:
        for key in self._client.scan_iter("llm:*"):
            self._client.delete(key)


# ============================================================================
# Single entry point for every model call.
#
# Chat models and embeddings are built from the LangChain integrations in the
# provided requirements (langchain-aws for Bedrock, langchain-groq, and
# langchain-huggingface), all running in-process. Provider, model IDs,
# endpoints and credentials come from the environment; nothing here names a
# model or endpoint. Every chat model shares a Redis-backed LLM cache.
# ============================================================================



class ModelRole(StrEnum):
    TRANSLATION = "translation"
    RAG = "rag"
    REASONING = "reasoning"


class ModelNotConfiguredError(RuntimeError):
    """Raised when a feature needs a model that has not been configured."""


class ModelCallError(RuntimeError):
    """Raised when the model provider returns an error or an unusable response."""


@dataclass(frozen=True)
class ModelStatus:
    translation: str
    rag: str
    reasoning: str
    embedding: str

    def as_dict(self) -> dict[str, str]:
        return {"translation": self.translation, "rag": self.rag, "reasoning": self.reasoning, "embedding": self.embedding}


def _to_messages(messages: list[dict[str, str]]) -> list[BaseMessage]:
    classes = {"system": SystemMessage, "user": HumanMessage}
    return [classes[message["role"]](content=message["content"]) for message in messages]


class LlmGateway:
    def __init__(self, settings: Settings, llm_cache: BaseCache | None) -> None:
        self._settings = settings
        self._llm_cache = llm_cache
        self._models = {
            ModelRole.TRANSLATION: settings.llm_translation_model.strip(),
            ModelRole.RAG: settings.llm_rag_model.strip(),
            ModelRole.REASONING: settings.llm_reasoning_model.strip(),
        }
        self._chat_cache: dict[ModelRole, BaseChatModel] = {}
        self._embeddings: Embeddings | None = None

    # ------------------------------------------------------------------ status
    def is_configured(self, role: ModelRole) -> bool:
        return bool(self._settings.llm_provider and self._models[role])

    @property
    def embeddings_configured(self) -> bool:
        return bool(self._settings.embedding_provider and (self._settings.embedding_model or self._settings.embedding_api_base))

    def status(self) -> ModelStatus:
        def chat_label(role: ModelRole) -> str:
            return f"{self._settings.llm_provider}:{self._models[role]}" if self.is_configured(role) else "not configured"

        embedding = self._settings.embedding_model or self._settings.embedding_api_base
        return ModelStatus(
            translation=chat_label(ModelRole.TRANSLATION), rag=chat_label(ModelRole.RAG), reasoning=chat_label(ModelRole.REASONING),
            embedding=f"{self._settings.embedding_provider}:{embedding}" if self.embeddings_configured else "not configured",
        )

    # ---------------------------------------------------------------- builders
    def chat_model(self, role: ModelRole, *, shared: bool = True) -> BaseChatModel:
        """Returns the chat model for a role. shared=False builds a separate instance
        (ragas adjusts the temperature of the model it is given)."""
        if not self.is_configured(role):
            raise ModelNotConfiguredError(
                f"No model configured for '{role.value}'. Set LLM_PROVIDER and LLM_{role.value.upper()}_MODEL in .env."
            )
        if shared and role in self._chat_cache:
            return self._chat_cache[role]
        try:
            model = self._build_chat(self._models[role])
        except Exception as exc:
            raise ModelNotConfiguredError(f"Could not set up the {role.value} model: {exc}") from exc
        if shared:
            self._chat_cache[role] = model
        return model

    def _build_chat(self, model_id: str) -> BaseChatModel:
        s = self._settings
        common: dict[str, Any] = {"temperature": 0.0, "cache": self._llm_cache}
        if s.llm_provider == "bedrock":
            from botocore.config import Config
            from langchain_aws import ChatBedrockConverse

            return ChatBedrockConverse(
                model_id=model_id, region_name=s.aws_region or None, endpoint_url=s.llm_api_base or None,
                config=Config(read_timeout=s.llm_timeout_seconds, retries={"max_attempts": s.llm_max_retries + 1}), **common,
            )
        if s.llm_provider == "groq":
            from langchain_groq import ChatGroq

            if not s.llm_api_key:
                raise ModelNotConfiguredError("LLM_API_KEY is required for the Groq provider.")
            return ChatGroq(model_name=model_id, groq_api_key=s.llm_api_key, groq_api_base=s.llm_api_base or None,
                            request_timeout=s.llm_timeout_seconds, max_retries=s.llm_max_retries, **common)
        raise ModelNotConfiguredError(f"Unsupported LLM_PROVIDER '{s.llm_provider}'.")

    def embeddings(self) -> Embeddings:
        if not self.embeddings_configured:
            raise ModelNotConfiguredError("No embedding model configured. Set EMBEDDING_PROVIDER and EMBEDDING_MODEL in .env.")
        if self._embeddings is None:
            s = self._settings
            try:
                if s.embedding_provider == "bedrock":
                    from langchain_aws import BedrockEmbeddings

                    self._embeddings = BedrockEmbeddings(model_id=s.embedding_model, region_name=s.aws_region or None,
                                                         endpoint_url=s.embedding_api_base or None)
                else:
                    from langchain_huggingface import HuggingFaceEndpointEmbeddings

                    # A dedicated endpoint URL takes precedence over a hosted model ID.
                    self._embeddings = HuggingFaceEndpointEmbeddings(
                        model=s.embedding_api_base or s.embedding_model,
                        huggingfacehub_api_token=s.embedding_api_key or None,
                    )
            except Exception as exc:
                raise ModelNotConfiguredError(f"Could not set up the embedding model: {exc}") from exc
        return self._embeddings

    # ------------------------------------------------------------------- calls
    def complete(self, role: ModelRole, messages: list[dict[str, str]], *, max_tokens: int = 1500) -> str:
        model = self.chat_model(role)
        try:
            response = model.invoke(_to_messages(messages), max_tokens=max_tokens)
        except ModelNotConfiguredError:
            raise
        except Exception as exc:
            raise ModelCallError(f"{role.value} model call failed: {exc}") from exc
        content = response.content if isinstance(response.content, str) else "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in response.content)
        if not content.strip():
            raise ModelCallError(f"{role.value} model returned an empty response")
        return content

    def complete_json(self, role: ModelRole, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        return parse_json_object(self.complete(role, messages, **kwargs))

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.embeddings()
        vectors: list[list[float]] = []
        batch_size = max(1, self._settings.embedding_batch_size)
        try:
            for start in range(0, len(texts), batch_size):
                vectors.extend(embeddings.embed_documents(texts[start:start + batch_size]))
        except Exception as exc:
            raise ModelCallError(f"embedding call failed: {exc}") from exc
        if len(vectors) != len(texts):
            raise ModelCallError(f"embedding call returned {len(vectors)} vectors for {len(texts)} inputs")
        return [list(map(float, vector)) for vector in vectors]


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extracts the first JSON object from a model response (tolerates code fences and prose)."""
    match = _JSON_BLOCK.search(text)
    if not match:
        raise ModelCallError("model response did not contain a JSON object")
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ModelCallError(f"model response was not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ModelCallError("model response JSON was not an object")
    return value


# ============================================================================
# Loads persona and prompt templates from the mounted prompts directory.
# ============================================================================

@lru_cache
def _load(name: str) -> dict[str, str]:
    path = get_settings().prompts_dir / name
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def persona(role: str) -> str:
    return _load("personas.yaml")[role].strip()


def render(template_name: str, **values: object) -> str:
    template = Template(_load("prompts.yaml")[template_name])
    return template.substitute({key: "" if value is None else str(value) for key, value in values.items()}).strip()


def messages(role: str, template_name: str, **values: object) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": persona(role)},
        {"role": "user", "content": render(template_name, **values)},
    ]


# ============================================================================
# Checks that every configured model answers, using the agent's real gateway code.
#
#     docker compose exec agent python -m llm
#
# Sends one short completion per chat role and one embedding through the same
# gateway the agent uses, and prints what worked. Responses are not cached.
# ============================================================================

def check_models() -> int:
    gateway = LlmGateway(get_settings(), llm_cache=None)  # no cache: always reach the provider
    failures = 0
    for role in ModelRole:
        if not gateway.is_configured(role):
            print(f"{role.value:<12} not configured")
            continue
        started = time.monotonic()
        try:
            reply = gateway.complete(role, [{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=10)
            print(f"{role.value:<12} ok in {time.monotonic() - started:.1f}s: {reply.strip()[:60]!r}")
        except Exception as exc:
            failures += 1
            print(f"{role.value:<12} FAILED: {exc}")

    if not gateway.embeddings_configured:
        print(f"{'embedding':<12} not configured")
    else:
        started = time.monotonic()
        try:
            [vector] = gateway.embed(["invoice audit"])
            print(f"{'embedding':<12} ok in {time.monotonic() - started:.1f}s: {len(vector)} dimensions")
        except Exception as exc:
            failures += 1
            print(f"{'embedding':<12} FAILED: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    code = check_models()
    sys.stdout.flush()
    # Skip interpreter teardown: some provider SDKs print harmless shutdown tracebacks.
    os._exit(code)
