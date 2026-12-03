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
