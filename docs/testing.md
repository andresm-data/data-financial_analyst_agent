# Tests (pytest)

The unit tests check the code around the model, never the model itself. They run without
Ollama, OpenAI, Langfuse, the `data/` folder, the real DuckDB file, the Chroma index or any
download, so they give the same result on a laptop and in CI.

## Run them

```bash
poetry install --with dev,demo   # pytest, pytest-cov, httpx (FastAPI's TestClient), ruff and Streamlit
poetry run pytest                # whole suite with coverage (same as `make test`)
poetry run pytest --no-cov -q    # quicker output, no coverage table
poetry run pytest tests/test_routing.py -k numbers   # one file, or the tests that match a name
```

The configuration is in `pyproject.toml` (`[tool.pytest.ini_options]`: `testpaths`,
`pythonpath` and the coverage options). Warnings are not hidden. The whole suite takes
about 7 s (about 17 s with Poetry startup and coverage).

## What they cover

| Area | Main files | What is checked |
|---|---|---|
| SQL validator | `test_sql_validator.py`, `test_sql_db.py`, `test_sql_tool.py` | A valid `SELECT` or CTE passes. `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ATTACH`, `COPY`, two statements, `UNION` and file readers (`read_csv`, paths as tables) are blocked, each with its own message. `LIMIT` is added or capped at 100. Empty or non-SQL input is `InvalidSQLError`. Writes fail on a temporary read-only DuckDB file. |
| Chunking | `test_chunking.py` | Chunk size and overlap come from a temporary `rag.yaml`. No chunk is longer than `chunk_size`. Metadata includes company, fiscal year, section and source file. Empty text gives no chunks. The versioned `config/rag.yaml` has positive integers. |
| Routing and nodes | `test_routing.py`, `test_agent_graph.py`, `test_classifier.py`, `test_agent_answer.py` | Every route in `ROUTES` has a destination. The node order of each route is checked with `stream`. A classifier failure (invalid route, unparseable output, model down) ends in `classify -> answer` with the error. `refuse` and answers without context do not call the model. |
| Agent limits and failures | `test_agent_run.py`, `test_agent_failures.py`, `test_agent_approval.py` | One retry for transient errors only. A low `recursion_limit` gives a clear message instead of `GraphRecursionError`. SQL repair stops after two retries. Tool failures are reported without invented figures. Human approval pauses and resumes. |
| API | `test_api.py`, `test_api_models.py` | `TestClient` runs the real `lifespan`. `/health` does not call the model. `/ask` returns a valid `AskResponse` through the real agent with fake models. Bad input gets 422, a wrong method 405, a missing graph 503, and an unexpected error a generic 500 without tracebacks or paths. |
| Demo | `test_demo_client.py`, `test_demo_app.py` | The API client with `httpx.MockTransport`: a good answer, each error code, API down, malformed response; `$` escaping; example questions not similar to the evaluation set. A smoke test of the page with Streamlit's `AppTest` (skipped if the `demo` group is not installed). |
| Ingestion, RAG, eval | other `test_*.py` | HTML to text, sections, tables, retrieval, reranking, grounding, pricing, benchmark helpers. |
| Test harness | `test_harness.py` | The network lock, the clean environment and the fake models themselves. |

## Fake models

Tests never call a real model. `tests/conftest.py` provides:

- `FakeStructuredModel`: a fake for the classifier, which uses `with_structured_output`
  (`FakeListChatModel` from `langchain_core` does not implement it). It returns the next
  reply from a list (a `RouteDecision`, a dict that is validated against the schema, `None`,
  or an exception to raise) and logs every call.
- `CountingFakeListChatModel`: `FakeListChatModel` with a call counter, for SQL generation
  and the `answer` node.
- `fake_models`: replaces `get_llm` in the modules that use it (`agent.classifier`,
  `agent.answer`, `sql.chain`), so the real nodes run with fake models. Tests also replace the
  retriever with a fixed list of chunks and run the SQL on a temporary DuckDB file.
- `mocks`: replaces what the nodes call (classifier, retriever, SQL tool, model) with
  functions that can fail a set number of times, for the retry and failure tests.

## How the network lock works

Three autouse fixtures in `tests/conftest.py` run for every test:

1. `network` patches `socket.socket.connect`, `connect_ex` and `socket.getaddrinfo`. Any
   connection fails with `NetworkBlockedError`, and so does any DNS lookup of a name other
   than `localhost`. Every attempt is recorded, and **the test fails at teardown if there was
   one**, even when the code caught the error. This matters because `errors.guard` turns any
   node error into a normal answer, so a model call that slipped through would otherwise go
   unnoticed. Unix sockets (used inside `asyncio` and the `TestClient`) are allowed. A test
   that starts its own local server can allow that address with `network.allow(address)`, as
   the hung-Ollama tests in `test_llm.py` do.
2. `clean_env` removes `OPENAI_API_KEY`, the Langfuse keys and URLs, `LLM_PROFILE`,
   `OLLAMA_BASE_URL` and `OLLAMA_HOST`, sets `LANGFUSE_TRACING_ENABLED=false`, and stops
   `llm.py` and `observability.py` from reading `.env`, which could add the keys back.
3. `fresh_caches` clears the cached models and chains (`get_llm`, `get_classifier`,
   `answer_llm`, `sql_chain`, `repair_chain`, `text_retriever`, `get_reranker`, the Langfuse
   handler) before and after each test, so a fake model never leaks into the next test.

To check it yourself, the suite also passes with the key removed and Ollama unreachable:

```bash
env -u OPENAI_API_KEY OLLAMA_HOST=http://127.0.0.1:1 OLLAMA_BASE_URL=http://127.0.0.1:1 poetry run pytest
```

## What they do not cover

- **The real model's behavior.** Routes, SQL and answers come from fake models, so the
  tests do not show that `llama3.2:3b` (or any other profile) classifies or answers well.
- **Answer quality.** Faithfulness, relevance and accuracy are measured by the evaluation
  scripts (`rag_eval`, `ragas_eval`, `eval/run_benchmark.py`). Those need Ollama and
  `data/`, and they are not part of `pytest`.
- **The real data and index.** Nothing reads `data/`, the real DuckDB file or the Chroma
  index, so a broken `make data` or an empty index is not caught here.
- **The manual check scripts** in `scripts/` (`check_sql_safety.py`, `check_api.py`,
  `try_agent_*.py`, `try_model_profiles.py`) stay as they are. `check_sql_safety.py` runs
  offline, while the others need Ollama, the data or a running API.

Three tests (`test_classifier.py`, `test_agent_refuse.py`, `test_sql_tool.py`) read the
versioned `eval/questions.csv`. They only check that the prompt examples are not copies of
evaluation questions, and they never send those questions to a model.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and on every pull request. One job
(`test`, `ubuntu-24.04`, 20-minute timeout) does, in this order:

1. Installs Poetry 2.4.1 with `pipx` and Python 3.14 with `actions/setup-python` (Poetry
   cache keyed on `poetry.lock`).
2. `poetry check --lock`: fails if `poetry.lock` is out of date with `pyproject.toml`.
3. `poetry install --with dev,demo` (the `demo` group is Streamlit, for the smoke test of the page).
4. `poetry run ruff check .` (rules `E`, `F`, `I`, `B`; settings in `[tool.ruff]`).
5. `poetry run ruff format --check .`
6. `poetry run pytest`

The workflow has read-only permissions (`contents: read`), uses no secrets and only the
official `actions/checkout` and `actions/setup-python`. `OLLAMA_HOST` and `OLLAMA_BASE_URL`
point to a closed port and Langfuse tracing is off, so nothing real can be called; the
network lock in `tests/conftest.py` fails any test that tries. A newer push to the same
branch cancels the run in progress.

### Reproduce it locally

From a fresh clone (no `data/`, no `.env`), with the same commands in the same order:

```bash
git clone --branch <branch> <repo> /path/to/clean-clone && cd /path/to/clean-clone
poetry check --lock
poetry install --with dev,demo
export OLLAMA_HOST=http://127.0.0.1:1 OLLAMA_BASE_URL=http://127.0.0.1:1 LANGFUSE_TRACING_ENABLED=false
env -u OPENAI_API_KEY poetry run ruff check .
env -u OPENAI_API_KEY poetry run ruff format --check .
env -u OPENAI_API_KEY poetry run pytest
```

To fix style before pushing: `poetry run ruff check --fix .` (safe fixes only) and
`poetry run ruff format .`.

The install is the slow part: `torch` (CPU wheel from the PyTorch index, no CUDA) and its
friends weigh about 1.6 GB, and `scikit-network` (pulled in by `ragas`) has no wheel for
Python 3.14, so it is compiled from source. The tests import `torch` through the embeddings
and the reranker modules, so it cannot be skipped without code changes.

### What CI does not cover

- **Answer quality and real models.** Only fake models run; no Ollama, no OpenAI.
- **The evaluation scripts** (`eval/`, `rag_eval`, `ragas_eval`) and the manual scripts in
  `scripts/`: Ruff checks their style, but they are not run.
- **The real data and index** (`data/`, DuckDB file, Chroma).
- **The Docker image.** `docker compose build` is not run in CI.
