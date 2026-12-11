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
