# HTTP API (FastAPI)

A small local API on top of the agent (`run_agent`). Code: `src/financial_analyst_agent/api.py`
(app and endpoints) and `src/financial_analyst_agent/api_models.py` (Pydantic models).

## Run it

```bash
ollama serve                                                     # if it is not running yet
poetry run uvicorn financial_analyst_agent.api:app --reload      # development, http://127.0.0.1:8000
poetry run python -m financial_analyst_agent.api                 # same, without --reload
```

Interactive docs: http://127.0.0.1:8000/docs. In `POST /ask` > "Try it out", the request body
comes with ready-made examples (made up, not in `eval/questions.csv`):

| Type | Example question | Expected route |
|---|---|---|
| Text | How does Goldman Sachs describe the risk of losing key employees in its 2023 10-K? | `text` |
| Figures | Give me the net income Citigroup reported for 2016. | `numbers` |
| Investment advice | Should I move my retirement savings into Truist shares this year? | `out_of_scope` |

Startup takes about 8 s: it loads the agent graph, the bge-small embeddings, the Chroma index
and the bge-reranker once, and logs `Startup finished in N s`. A question takes from a few
seconds to a few minutes with `llama3.2:3b` on CPU.

The app lives inside the package (`financial_analyst_agent.api:app`), not in `src/api.py`:
the repo uses the `src/` layout, so `src` itself is not a package.

## Example with curl

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Give me the net income Citigroup reported for 2016."}'
```

Response (9 Dec 2026, profile `local`, llama3.2:3b on CPU):

```json
{
  "answer": "Citigroup reported a net income of USD 14.912 billion for 2016. (financials table)\n\nSources:\n  - financials table (SQL query above; amounts in US dollars)",
  "route": "numbers",
  "sources": [],
  "sql": "SELECT\n  value / 1e9 AS net_income_usd_bn\nFROM financials\nWHERE\n  company = 'C' AND metric = 'NetIncomeLoss' AND fiscal_year = 2016\nLIMIT 100",
  "latency_ms": 120214
}
```

```bash
curl -s http://127.0.0.1:8000/health
```

## Endpoints

### `POST /ask`

Request (`AskRequest`):

```json
{"question": "Give me the net income Citigroup reported for 2016."}
```

- `question` is trimmed; it cannot be empty and has at most 1000 characters (about 250 tokens),
  so the question leaves room for the context in the 4096-token window of the local model.
- Unknown fields are rejected. Invalid requests get **422** and the agent is not run.

Response (`AskResponse`):

| Field | Meaning |
|---|---|
| `answer` | The agent's answer, with its `Sources:` block. Expected failures are explained here. |
| `route` | `text`, `numbers`, `both` or `out_of_scope`; `null` if the classifier failed. |
| `sources` | 10-K excerpts used: `company`, `year`, `section`, `source_file`. Empty for figures and refusals. |
| `sql` | SQL run on the `financials` table, or `null`. |
| `latency_ms` | Time spent in the agent, measured with `time.perf_counter`. |

Status codes:

| Code | When | Body |
|---|---|---|
| 200 | Answered, including expected failures and refusals (see below) | `AskResponse` |
| 405 | Wrong method, for example `GET /ask` | `{"detail": "Method Not Allowed"}` |
| 422 | Empty or blank question, missing `question`, more than 1000 characters, wrong type, extra field, or a body that is not JSON | FastAPI validation errors |
| 500 | Unexpected exception | `{"detail": "The server could not answer this question because of an internal error."}` |
| 503 | The agent graph was not loaded at startup | `{"detail": "The agent is not loaded yet. ..."}` |

- **Expected agent failures** (a tool failed, Ollama is down, investment advice refused, step
  limit reached) are normal **200** responses with a clear message in `answer`. The API does not
  change the agent's logic: `run_agent` never raises.
- **Unexpected exceptions** give **500** with a generic message
  (`The server could not answer this question because of an internal error.`). The traceback goes
  only to the server log, never to the client.
- **503** if the agent graph could not be loaded at startup.

### `GET /health`

Returns at once, without calling the model:

```json
{"status": "ok", "graph_loaded": true, "text_index_loaded": true, "database_found": true,
 "missing": [], "profile": "local", "provider": "ollama", "model": "llama3.2:3b",
 "require_sql_approval": false, "startup_seconds": 8.02}
```

`missing` lists, in plain words, what is missing or failed to load: the agent graph, the 10-K
search index (`data/chroma`) or the figures database (`data/processed/finance.duckdb`), each with
the command that builds it. It is empty when everything is ready. `database_found` is checked on
every call; `text_index_loaded` only at startup, so restart the API after building the index.
`/health` does not contact Ollama, so it does not tell whether the model has been pulled.

It answers **503** with `"status": "unavailable"` if the graph is not loaded. `text_index_loaded`
is `false` if Chroma could not be preloaded (for example, an empty index): the API still starts,
and text questions answer with the error of the search node. No secrets are returned (the
profile's `api_key_env` is left out).

## Design decisions and limits

- **Human approval of SQL is always off.** `/ask` calls `run_agent(question,
  require_sql_approval=False)`, whatever `config/agent.yaml` says, because the API has no flow to
  resume a paused run (`resume_agent`). If the agent ever paused anyway, `/ask` would answer 500.
- **Read-only database.** The SQL tool opens `finance.duckdb` with `read_only=True` and no external
  access, behind the SQL validator. The API adds no write path.
- **Thread safety.** The endpoints are plain `def`, so FastAPI runs them in its thread pool and
  `/health` keeps answering while the model works. DuckDB is safe here because the SQL tool opens
  one connection per query (`sql/tool.run_sql`), never a shared one.
- **Graph loaded once.** The `lifespan` handler builds the graph at startup and keeps it in
  `app.state.graph`; `build_graph()` is cached, so `run_agent` uses that same graph. On shutdown it
  flushes pending Langfuse traces (a no-op without tracing).
- **Local only.** Uvicorn listens on `127.0.0.1:8000`. There is **no authentication and no CORS**:
  do not expose it on a network as it is.
- **Memory grows with each question.** The graph uses LangGraph's `MemorySaver`, and every
  `run_agent` call stores its checkpoints under a new `thread_id`. They are never deleted, so a
  long-running server slowly uses more memory. Restart it, or change the checkpointer, before any
  long-running use.
- **One model request at a time.** Ollama answers requests one after another on this machine,
  so parallel `/ask` calls queue for the model; their `latency_ms` includes that wait. They do not
  mix: each run has its own `thread_id` and state (checked by `scripts/check_api.py`).
- **Slow on CPU.** With llama3.2:3b on CPU a question takes about 30 s (refusal) to 2 min (figures).

## Check

```bash
poetry run pytest tests/test_api.py tests/test_api_models.py   # no server, no model
poetry run python scripts/check_api.py                         # real server, Ollama, Chroma, DuckDB
```

`scripts/check_api.py` starts uvicorn in the background with its output in a log file, waits for
`/health`, sends three made-up questions (text, figures, investment advice), prints each full
response and validates it against `AskResponse`, runs the returned SQL by hand in read-only mode,
checks that `latency_ms` matches the time measured by the client, runs the negative cases
(422, 405) and sends the text and figures questions at the same time to check that the answers
do not mix and that `/health` still answers. Then it stops the server and checks that port 8000 is
free; with `--keep-running` it leaves the server up to try `/docs` by hand. The questions are not in `eval/questions.csv` (the
script and a unit test check it with `difflib`, similarity at most 0.8).
