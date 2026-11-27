PY ?= python
export PYTHONPATH := src

.PHONY: install install-all ingest test eval eval-holdout api ui report audit docker lint

install:        ## minimal offline install
	$(PY) -m pip install -e ".[dev]"

install-all:    ## Claude + neural models + API + UI
	$(PY) -m pip install -e ".[all]"

ingest:
	$(PY) -m policy_rag.cli ingest

test:
	POLICY_RAG__LLM__PROVIDER=offline POLICY_RAG__EMBEDDINGS__BACKEND=lsa POLICY_RAG__RERANKER__BACKEND=lexical $(PY) -m pytest

eval:
	$(PY) -m policy_rag.cli eval

eval-holdout:
	$(PY) -m policy_rag.cli eval --set holdout

api:
	uvicorn policy_rag.api.main:app --reload --port 8000

ui:
	streamlit run src/policy_rag/ui/app.py

report:
	$(PY) -m policy_rag.cli report

audit:
	$(PY) -m policy_rag.cli audit --verify

docker:
	docker compose up --build

lint:
	ruff check src tests
