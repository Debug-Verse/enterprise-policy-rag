# Multi-stage image. Build arg EXTRAS picks the feature set:
#   docker build -t policy-rag .                          # Claude + API + UI (LSA/lexical retrieval)
#   docker build --build-arg EXTRAS=all -t policy-rag .   # + neural embeddings/reranker (larger)
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

ARG EXTRAS="llm,api,ui"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install ".[${EXTRAS}]"

COPY config ./config
COPY data ./data
COPY eval ./eval

# Non-root runtime user; index + audit log live on a volume.
RUN useradd --create-home appuser && mkdir -p /app/.index && chown -R appuser /app
USER appuser
ENV POLICY_RAG_CONFIG=/app/config/settings.yaml

# Build the index at image build time so containers start instantly.
RUN python -m policy_rag.cli ingest --force

EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "policy_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
