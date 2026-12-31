"""DEVELOPMENT AND TESTING ONLY - not part of the deployed stack.

A tiny server that imitates the Groq chat API and a Hugging Face embedding
endpoint with deterministic responses. It lets the full pipeline, including
the real LangChain provider classes and the ragas evaluator, be exercised
before the company models are configured. Its outputs are crude by design and
say nothing about the quality of a real model.

Run:   python tests/fake_model_server.py           (listens on 127.0.0.1:4010)
Use:   LLM_PROVIDER=groq  LLM_API_BASE=http://127.0.0.1:4010  LLM_API_KEY=dev
       LLM_TRANSLATION_MODEL=fake-chat  LLM_RAG_MODEL=fake-chat  LLM_REASONING_MODEL=fake-chat
       EMBEDDING_PROVIDER=huggingface  EMBEDDING_API_BASE=http://127.0.0.1:4010/embed
"""

from __future__ import annotations

import hashlib
import os
import json
import math
import re

import uvicorn
from fastapi import FastAPI, Request

app = FastAPI()
CALLS = {"chat": 0, "embeddings": 0}
DIMENSIONS = 256
_GLOSSARY = {
    "rechnungsnummer": "Invoice number", "rechnungsdatum": "Invoice date", "bestellnummer": "Order number",
    "artikelcode": "Item code", "beschreibung": "Description", "menge": "Quantity", "preis": "Price",
    "gesamt": "Total", "zwischensumme": "Subtotal", "mwst": "VAT", "gesamtbetrag": "Total amount",
    "transportkisten": "transport crates", "sicherheitswesten": "safety vests", "deutschland": "Germany",
    "zahlbar innerhalb von 30 tagen ohne abzug": "payable within 30 days without deduction",
    "factura no": "Invoice No", "fecha": "Date", "referencia de pedido": "Order reference", "código": "Code",
    "descripción": "Description", "cantidad": "Quantity", "precio": "Price", "iva": "VAT",
    "cajas de cartón": "cardboard boxes", "etiquetas adhesivas": "adhesive labels", "españa": "Spain",
    "de abril de": "April", "av. del puerto": "Port Avenue",
}


def _translate(text: str) -> str:
    for source, target in sorted(_GLOSSARY.items(), key=lambda item: len(item[0]), reverse=True):
        text = re.sub(re.escape(source), target, text, flags=re.IGNORECASE)
    return text


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower())


def _embed(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for word in _words(text):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def _reply(system: str, user: str) -> str:
    probe = "low-confidence-probe" in user
    # ragas RAG-triad prompts (context relevance, groundedness, answer relevance)
    if "Relevance score is" in user:
        return "0" if probe else "2"
    if "Groundedness score is" in user:
        return "0" if probe else "2"
    if "noncommittal" in user:
        response = user.rsplit("response", 1)[-1]
        return json.dumps({"question": " ".join(_words(response)[:20]), "noncommittal": 1 if probe else 0})
    if "translator" in system:
        text = user.split("<<<", 1)[1].rsplit(">>>", 1)[0].strip()
        return json.dumps({"translation": _translate(text), "confidence": 0.93})
    if "accounts-payable auditor" in system:
        recommendation = re.search(r"Recommendation: (\w+)", user).group(1)
        return f"[fake model] Recommendation is {recommendation} based on the listed findings."
    if "match invoice line items" in system:
        return json.dumps({"line_number": None})
    if "rewrite search queries" in system:
        return re.search(r"Original question: (.*)", user).group(1) + " discrepancy report details"
    if "strict evaluator" in system:
        answer = user.split("Answer:", 1)[1]
        context = user.split("Context:", 1)[1].split("Answer:", 1)[0]
        answer_words = set(_words(answer))
        grounded = len(answer_words & set(_words(context))) / max(len(answer_words), 1)
        score = 0.3 if "low-confidence-probe" in user else round(min(1.0, 0.5 + grounded / 2), 3)
        return json.dumps({"answer_relevance": score, "groundedness": score, "context_relevance": score, "feedback": "fake judge"})
    if "answer auditors' questions" in system:
        context = user.split("Context:", 1)[1].split("Question:", 1)[0].strip()
        first_block = context.split("\n\n")[0]
        evidence = " ".join(line.strip() for line in first_block.splitlines()[1:4])
        return f"[fake model] According to the records: {evidence}"
    return "[fake model] ok"


@app.post("/v1/chat/completions")
@app.post("/openai/v1/chat/completions")  # Groq API path
async def chat(request: Request) -> dict:
    body = await request.json()
    CALLS["chat"] += 1
    system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
    user = next((m["content"] for m in body["messages"] if m["role"] == "user"), "")
    content = _reply(system, user)
    return {
        "id": f"fake-{CALLS['chat']}", "object": "chat.completion", "created": 0, "model": body["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


@app.post("/v1/embeddings")
async def embeddings(request: Request) -> dict:
    body = await request.json()
    CALLS["embeddings"] += 1
    inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
    return {"object": "list", "model": body["model"], "usage": {"prompt_tokens": 1, "total_tokens": 1},
            "data": [{"object": "embedding", "index": i, "embedding": _embed(text)} for i, text in enumerate(inputs)]}


@app.post("/embed")  # Hugging Face feature-extraction endpoint
async def feature_extraction(request: Request) -> list:
    body = await request.json()
    CALLS["embeddings"] += 1
    inputs = body["inputs"] if isinstance(body["inputs"], list) else [body["inputs"]]
    return [_embed(text) for text in inputs]


@app.get("/calls")
def calls() -> dict:
    return CALLS


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("FAKE_MODEL_HOST", "127.0.0.1"), port=4010, log_level="warning")
