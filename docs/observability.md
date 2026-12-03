# Observability with Langfuse

The agent can send traces to a self-hosted Langfuse (setup of 3 Dec, Langfuse v4).
Tracing is optional. Without Langfuse keys, or with Langfuse down, the agent works the same.

## Where Langfuse lives

Langfuse runs **outside this repo**, in `~/langfuse`, which is a clone of
https://github.com/langfuse/langfuse that uses its upstream `docker-compose.yml`
(guide: https://langfuse.com/self-hosting/docker-compose). Its compose file and
secrets are never committed here.

Local files in `~/langfuse` (not part of upstream):

- `.env`: random secrets for every value marked `# CHANGEME` (each made with
  `openssl rand -hex 32`, mode `600`, ignored by that repo's git).
- `docker-compose.override.yml`: binds the web UI (3000) and MinIO (9090/9091) to
  `127.0.0.1` only, and keeps the optional AI gateway off with a compose profile.

## Commands

```bash
cd ~/langfuse
docker compose up -d        # start (first run pulls about 1 GB of images)
docker compose ps           # status; wait for web and worker to be up
docker compose stop         # stop, keeping data
docker compose start        # start again after stop
docker compose down         # remove containers, keeping data volumes
git pull && docker compose pull && docker compose up -d   # upgrade
```

Health check: `curl http://127.0.0.1:3000/api/public/health`

UI: http://localhost:3000

## Resources

The guide asks for at least 4 cores, 16 GiB of memory and 100 GiB of disk. On a
7 GiB laptop the six containers use about 3 GiB of RAM when idle. Stop Langfuse
(`docker compose stop`) when you are not tracing, to leave memory for Ollama.

## How the agent sends traces

`financial_analyst_agent/observability.py` adds the Langfuse `CallbackHandler`
(Python SDK v5, `from langfuse.langchain import CallbackHandler`) to the graph
config in `run_agent` and `resume_agent`. It reads these variables from the
package `.env` (template: `src/financial_analyst_agent/.env.example`):

| Variable | Value |
|---|---|
| `LANGFUSE_PUBLIC_KEY` | project public key (`pk-lf-...`) |
| `LANGFUSE_SECRET_KEY` | project secret key (`sk-lf-...`) |
| `LANGFUSE_BASE_URL` | `http://localhost:3000` (if empty, the SDK uses Langfuse Cloud) |

- Without both keys, tracing is off and the log has one line:
  `Langfuse tracing disabled: ... not set`. `LANGFUSE_TRACING_ENABLED=false`
  turns it off even with keys (the tests do this).
- Each question is one trace named `financial-analyst-agent`, tagged with the
  model profile (`llm_profile:local` or `llm_profile:api`) and with the
  `thread_id` as its session. The trace id is derived from the `thread_id`
  (`Langfuse.create_trace_id(seed=thread_id)`), so a resume after human
  approval lands in the same trace as the pause, as a second `LangGraph` root.
  The SDK does not link them by itself, because `graph.invoke()` returns the
  interrupt instead of raising it to the callback.
- If Langfuse is down, spans are exported in the background and dropped; the
  agent still answers. Short-lived scripts call `observability.flush()` before
  they exit.
