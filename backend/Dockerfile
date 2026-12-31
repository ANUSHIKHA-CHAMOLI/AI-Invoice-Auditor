# Agent: LangGraph audit workflow, RAG pipeline and HTTP API on port 8000.
# Built by compose with the repository root as the context; Dockerfile.dockerignore
# (next to this file) lets only requirements.txt, constraints.txt and the agent code through.
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RAGAS_DO_NOT_TRACK=true

# 1. OS packages (change rarely): Tesseract with the languages in the dataset.
#    PDF rendering for OCR is done by PyMuPDF from requirements.txt, so Poppler is not needed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-deu tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*

# Unprivileged runtime user. Match APP_UID to your host user if the incoming folder is a bind mount on Linux.
ARG APP_UID=1000
RUN groupadd --system --gid "${APP_UID}" app \
    && useradd --system --uid "${APP_UID}" --gid app --home-dir /app --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/outputs/reports /app/config /app/prompts /data/incoming \
    && chown -R app:app /app /data

WORKDIR /app

# 2. Python dependencies (change occasionally), from the provided requirements.txt.
#    The dashboard (streamlit) and the test runner (pytest) are not needed in this image.
COPY requirements.txt constraints.txt ./
RUN grep -viE '^(streamlit|pytest)\b' requirements.txt > agent-requirements.txt \
    && pip install -r agent-requirements.txt -c constraints.txt

# 3. Application code (changes often).
COPY --chown=app:app backend/settings.py backend/database.py backend/llm.py backend/extraction.py \
     backend/validation.py backend/rag.py backend/workflow.py backend/main.py ./

USER app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
