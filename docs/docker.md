# Running with Docker Compose

`docker-compose.yml` runs two services:

| Service | Image | Port (host) | What it does |
|---|---|---|---|
| `ollama` | `ollama/ollama:0.17.7` | `127.0.0.1:11434` | Serves the chat model (`llama3.2:3b`). Same version as the local server, so the default 4096-token window is the same. |
| `api` | built from `Dockerfile` (`python:3.14.10-slim`) | `127.0.0.1:8000` | `POST /ask` and `GET /health` (see [`api.md`](api.md)), as user `app` (UID 1000), not root. |

Ports are published on `127.0.0.1` only. The API reaches Ollama inside the Compose network at
`http://ollama:11434` (`OLLAMA_BASE_URL`) and uses the `local` profile (`LLM_PROFILE`). No API key
and no `.env` file are used: the image has no `.env`, no data and no models.

## Pull the model (once)

The model is not in any image. Pull it into the `ollama` volume once, with the stack running:

```bash
docker compose exec ollama ollama pull llama3.2:3b    # ~2 GB
docker compose exec ollama ollama list
```

It stays in the `financial-analyst-agent_ollama_models` volume: `docker compose down` and `up`
do not download it again. This volume is separate from the models of an Ollama installed on the
host.

## What is mounted

| Host | Container | Mode | Content |
|---|---|---|---|
| `./data/chroma` | `/app/data/chroma` | read-write | Chroma index of the 10-K chunks |
| `./data/processed` | `/app/data/processed` | **read-only** | `finance.duckdb` (and the other processed files) |
| volume `hf_cache` | `/home/app/.cache/huggingface` | read-write | `BAAI/bge-small-en-v1.5` and `BAAI/bge-reranker-base` |
| volume `ollama_models` | `/root/.ollama` | read-write | Ollama models |

`data/` is ignored by git and never enters the image. Build it on the host, outside Docker, with
the project's existing commands (see the README):

```bash
make data                     # 10-Ks, sections and data/processed/finance.duckdb
poetry run chunks             # chunks of the sections
poetry run index_chunks       # data/chroma (~14 min on CPU)
```

The first start with an index downloads the embeddings and the reranker (~1.2 GB) from Hugging
Face before the API listens, so `/health` can take several minutes to answer the first time
(the healthcheck allows 20 minutes). Later starts read them from the `hf_cache` volume (about
40 s). The warning `You are sending unauthenticated requests to the HF Hub` is harmless: no
`HF_TOKEN` is needed.

## Requirements

- Docker Engine with the Compose v2 plugin (tested with Docker 29.9.3 and Compose v5.7.0). No GPU.
- Disk: API image ~1.9 GB, `ollama/ollama:0.17.7` image, `llama3.2:3b` (~2 GB), Hugging Face
  cache (~1.2 GB).
- Free host ports `127.0.0.1:8000` and `127.0.0.1:11434`: stop a host Ollama first
  (`systemctl stop ollama`), or the `ollama` service cannot publish its port.

## Build and run

```bash
mkdir -p data/chroma data/processed                 # see "Clean clone" below
docker compose up --build -d
docker compose exec ollama ollama pull llama3.2:3b  # first time only
docker compose ps                                   # both services "healthy"
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What deposits did Morgan Stanley report for fiscal year 2018?"}'
docker compose logs -f api
docker compose down          # stop; keeps data/ and the named volumes
```

`docker compose down -v` also deletes the volumes, and the model and the Hugging Face cache must
be downloaded again. Measured on this project: a cold image build takes about 5 minutes; with the
dependency layer cached, a code change rebuilds in seconds.

## Clean clone: what to expect

A fresh clone has no `data/` (it is ignored by git) and no `.env`. `docker compose up` still
starts both services and they become healthy, but the API runs in degraded mode:

```json
{"status": "ok", "graph_loaded": true, "text_index_loaded": false, "database_found": false,
 "missing": ["10-K search index: data/chroma is empty or could not be loaded (run `poetry run chunks` and `poetry run index_chunks`, then restart)",
             "figures database: data/processed/finance.duckdb not found (run `make data`)"], ...}
```

- `POST /ask` with an out-of-scope question (investment advice, predictions) answers the fixed
  refusal: the classifier calls the model once and no answer is generated.
- Text questions answer "the 10-K search index is empty. Build it with `poetry run index_chunks`";
  figure questions answer "the financials database could not be opened". Both come back with
  status 200 and no traceback. `/health` does not contact Ollama, so it does not tell whether
  the model has been pulled.
- **Create `data/chroma` and `data/processed` before the first `up`.** If they do not exist, Docker
  creates them owned by root: Chroma then cannot create its database (text questions get a
  generic "unexpected error" instead of the message above) and `make data` on the host cannot
  write into them. To fix it: `sudo chown -R "$USER": data`.
- After building the data, restart the API (`docker compose restart api`): the index is loaded
  at startup. The first start with an index downloads the embeddings and the reranker (see above).
- The container runs as UID 1000 (`id -u` on the host is 1000 on most single-user Linux
  machines). With another UID, Chroma may not be able to open `data/chroma`; change its owner
  or the UID in the `Dockerfile`.

## Without Docker

```bash
poetry install
ollama serve                 # or the system service; then: ollama pull llama3.2:3b
poetry run uvicorn financial_analyst_agent.api:app   # http://127.0.0.1:8000
```

Details of the endpoints: [`api.md`](api.md).
