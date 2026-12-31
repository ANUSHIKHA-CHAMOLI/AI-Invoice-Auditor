# Dashboard: Streamlit human-in-the-loop UI on port 8501.
# Installs only the packages it needs, taken from the provided requirements.txt.
# Built with the repository root as the context; Dockerfile.dockerignore lets only
# requirements.txt, constraints.txt and the dashboard files through.
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app && chown app:app /app

WORKDIR /app
COPY requirements.txt constraints.txt ./
# Streamlit, an HTTP client and the PostgreSQL driver, with the versions pinned there.
RUN grep -iE '^(streamlit|httpx|psycopg)\b' requirements.txt > ui-requirements.txt \
    && pip install -r ui-requirements.txt -c constraints.txt
COPY --chown=app:app frontend/.streamlit ./.streamlit
COPY --chown=app:app frontend/app.py ./

USER app
EXPOSE 8501
# .streamlit/config.toml binds to 0.0.0.0 so the dashboard is reachable from the host.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
