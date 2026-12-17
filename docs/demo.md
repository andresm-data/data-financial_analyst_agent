# Chat demo (Streamlit)

A small chat page on top of the HTTP API. It is only a client: every question goes to
`POST /ask` (see [`api.md`](api.md)), never to the agent code directly, so each answer carries the
"not investment advice" disclaimer and respects the request time limit.

## Run it

```bash
poetry install --with demo                                # Streamlit is in its own group
poetry run uvicorn financial_analyst_agent.api:app        # terminal 1: the API (needs Ollama running)
poetry run streamlit run demo/app.py                      # terminal 2: http://127.0.0.1:8501
```

Run both commands from the root of the repo: Streamlit reads `.streamlit/config.toml` from there.
That file makes it listen only on `127.0.0.1`, turns telemetry off and keeps error details out of
the page.

## What the page shows

- The answer of the agent, with its disclaimer.
- A "Details" section under each answer with the route, the 10-K sources (one line per section),
  the SQL if there was any, and the latency. These are the fields of the API response.
- Three example buttons, one per route (`text`, `numbers`, `both`). The questions are in
  `src/financial_analyst_agent/demo/examples.py`; a test checks that they are not similar to the
  ones in `eval/questions.csv`.
- A warning at the top if the API does not answer, or if `GET /health` says that data is missing.
- A short message for each error: question not accepted (422), internal error (500), agent not
  loaded (503), time limit reached (504), API not reachable, or a response that is not valid.

While a question is running, the buttons and the text box are disabled, so it is sent only once.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `API_URL` | `http://127.0.0.1:8000` | Address of the API |
| `API_TIMEOUT_SECONDS` | `250` | How long the page waits for an answer. Keep it a little above `REQUEST_TIMEOUT_SECONDS` of the API (240 by default), so the API is the one that stops, with its 504. |

They are read from the environment of the Streamlit process. The demo needs no key.

## What it does not do

- **No memory.** The page keeps the messages on screen, but each question is sent alone and the
  agent answers it without the earlier ones. Reloading the page clears them.
- **Not a SQL console.** It shows the SQL the agent ran; it cannot run or edit SQL.
- **No login.** It is for local use. Do not expose it on a network.
- **It can be slow.** With `llama3.2:3b` on CPU an answer can take a few minutes. A question that
  needs both text and figures is the slowest, and can reach the time limit on a busy machine. If
  it does, start the API with a higher one, for example `REQUEST_TIMEOUT_SECONDS=400`, and the
  demo with `API_TIMEOUT_SECONDS=410`.

## Code

| File | Content |
|---|---|
| `demo/app.py` | The page |
| `src/financial_analyst_agent/demo/client.py` | HTTP client and error messages, without Streamlit |
| `src/financial_analyst_agent/demo/text.py` | Escapes `$` and other characters: Streamlit reads a pair of `$` as a LaTeX formula |
| `tests/test_demo_client.py`, `tests/test_demo_app.py` | Tests without network. The second one is skipped if Streamlit is not installed. |
