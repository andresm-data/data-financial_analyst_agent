# Security: secret scan and safety rules

Last scan: 2026-12-15, before the first review for publishing on GitHub. Result: **no real
secret** in the tracked files or anywhere in the git history. No key value is written in this
document.

## Project rules

- **No keys in the repo.** Keys (Langfuse, OpenAI) only go in `src/financial_analyst_agent/.env`,
  which git ignores. The user pastes them there; they are never written in code, YAML, docs,
  commits, logs or reports. `config/models.yaml` only names the variable (`api_key_env`).
- **`.env` and its variants are ignored.** `.gitignore` has `.env` and `.env.*`, with the
  exception `!.env.example`. `.env.example` only lists variable names, with empty or harmless
  example values (`LLM_PROFILE=local`, a localhost URL, `REQUEST_TIMEOUT_SECONDS=400`).
  `.dockerignore` keeps `.env*` out of the Docker image, and `docker-compose.yml` sets only
  non-secret variables.
- **No data in git.** `data/` (SEC downloads, `finance.duckdb`, Chroma folders `data/chroma*`) and
  `*.duckdb` are ignored and rebuilt with `make data`. Nothing from `data/` is pushed.
- **DuckDB is read-only for the agent.** It is opened with `read_only=True` and
  `enable_external_access=false`, behind the SQL validator (`sql/validator.py`). See
  `docs/safety_checks.md`.
- **CI has no secrets.** `.github/workflows/ci.yml` sets no keys and runs the hermetic tests with
  Ollama unreachable.
- **The API never returns tracebacks, paths or environment values** (500 and 504 have generic
  messages) and every agent answer carries the "not investment advice" disclaimer.

## What was checked

| Check | Tool | Scope | Result |
|---|---|---|---|
| Secret rules (~200 built-in rules) | gitleaks 8.30.1, `--redact` | history of all refs (`--log-opts=--all`: 249 commits, 30 of them merges, in 45 refs: local and remote branches and tags) | 0 findings |
| Same | gitleaks 8.30.1, `dir` mode | export of the files tracked in `HEAD` (`git archive`) | 0 findings |
| Own patterns | `scripts/check_secrets.py` (`git grep -P` on every tree of `git rev-list --all`) | 249 revisions | 12 matches, all false positives (below) |
| Real `.env` values | `git grep -F` with each value, never printed | 249 revisions, plus commit and tag messages | the keys and `SEC_USER_AGENT`: 0 hits; `LANGFUSE_BASE_URL` is a localhost URL used in the docs |
| Files that should never be tracked | `git log --all --diff-filter=A --name-only` | whole history | no `.env` (only `.env.example`), `*.pem`, `*.key`, `*.duckdb`, Chroma or Langfuse dumps; see note on `data/` |
| `.gitignore` | `git check-ignore -v` | `.env`, `.env.local`, `src/financial_analyst_agent/.env`, `.env.prod`, `data/`, `data/chroma`, `finance.duckdb` | all ignored; `.env.example` not ignored |
| Config and infrastructure | manual reading | `config/*.yaml`, `docker-compose.yml`, `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, `pyproject.toml` | no keys; only variable names |
| Remote URL | `git remote -v`, `git config` | `origin` | SSH URL without credentials; no credential helper or `insteadOf` in the repo config |

Patterns of `scripts/check_secrets.py`: OpenAI (`sk-`, `sk-proj-`), Langfuse (`pk-lf-`, `sk-lf-`),
GitHub (`ghp_`, `github_pat_`), Hugging Face (`hf_`), AWS (`AKIA`), Slack (`xoxb-`, `xoxp-`),
`-----BEGIN ... PRIVATE KEY-----`, `Authorization: Bearer ...`, and assignments of a literal value
to names containing `api_key`, `secret`, `password` or `token`. Matches are shown only as file,
line, first revision, pattern type and the first 4 characters followed by asterisks.

### False positives, one by one

| Match | Where | Why it is not a secret |
|---|---|---|
| `pk-l****`, `sk-l****` | `tests/test_observability.py` (`FAKE_PK, FAKE_SK = ...`) | Fake Langfuse keys for the tests (17 characters, made-up values); they do not match the real keys |
| `SECRET = /hom****` | `tests/test_agent_failures.py` | Made-up path in a test that checks that paths do not reach the client |
| `api_key_env = OPEN****` | `config/models.yaml` | The name of the variable (`OPENAI_API_KEY`), not its value |
| `TOKEN_PATTERN = re.c****` | `rag/retrieval.py` | Regular expression for BM25 word tokens |
| `tokens = line****` | `rag/tables.py` | Word tokens of a table line |
| `TOKENS = 1_00****` | `pricing.py` | Number of tokens in a million (price unit) |
| `tokens = 1_00****` | `tests/test_run_benchmark.py` | Token count in a test |
| `token = _cou****`, `tokens' = coun****`, `tokens_incomplete' = coun****` | `eval/run_benchmark.py` | Token counters of the benchmark |
| `tokens' = usag****` | `scripts/try_agent_graph.py` | Token usage of a model call |

### Note on `data/` in the history

Two files under `data/` were tracked for a while and removed from tracking on 3 Nov 2026
(`6065d3b fix(git): ignore data/ and stop tracking generated data files`):
`data/raw/facts/.gitkeep` (empty) and `data/processed/filings.csv` (19 rows of public SEC filing
metadata: ticker, name, CIK, form, accession number, dates and EDGAR URL; no e-mail and no key).
They are public data, not secrets, so the history was not rewritten.

### Evaluation results and docs

`eval/results/*.csv` with a `contexts` column (`chunk_*.csv`, `local*.csv`, `ragas_local*.csv`)
hold excerpts of the public 10-K filings. They were covered by both gitleaks scans and the pattern
scan, with no findings. The same goes for `docs/`.

### Not checked

- **Docker image.** The Docker daemon was not running on this machine, so `docker history
  --no-trunc` and `docker run --rm <image> env` were not run. The image's `.dockerignore` excludes
  `.env*` and `data/`, and `docker-compose.yml` sets only `OLLAMA_BASE_URL`, `LLM_PROFILE` and
  `REQUEST_TIMEOUT_SECONDS`. Run the commands below when the daemon is up.
- **The remote copy.** The local reflog of `origin/main` shows pushes up to `9a0ad1a`, so the
  history up to that commit is probably already on GitHub. The scan covered that history too, and
  it is clean. The SSH fetch needs the user's key, so it was not refreshed today.

## How to repeat it

gitleaks is installed outside the project (official release binary, checksum checked against
`gitleaks_<version>_checksums.txt`), for example in `~/.cache/faa-ci/tools/gitleaks/`:

```bash
GL=~/.cache/faa-ci/tools/gitleaks/gitleaks
# Whole history: every branch, remote branch and tag
$GL git . --log-opts="--all" --redact --no-banner
# Files tracked in HEAD only (data/ and .env are not exported)
mkdir -p /tmp/head && git archive HEAD | tar -x -C /tmp/head && $GL dir /tmp/head --redact --no-banner
# Own patterns on every revision (prints only masked prefixes)
poetry run python scripts/check_secrets.py
# Files that should never have been tracked
git log --all --diff-filter=A --name-only --format= | sort -u \
  | grep -E '(^|/)\.env|\.pem$|\.key$|\.duckdb|^data/|chroma|langfuse'
# Ignore rules
git check-ignore -v .env src/financial_analyst_agent/.env data/ data/chroma
# Docker image, when it exists and the daemon runs
docker history --no-trunc financial-analyst-agent-api:0.21.2 | grep -Ei 'key|secret|token'
docker run --rm --entrypoint env financial-analyst-agent-api:0.21.2 | cut -d= -f1
```

If a real key ever shows up: do not rewrite history or push. Revoke and regenerate the key first,
then decide how to clean the history.
