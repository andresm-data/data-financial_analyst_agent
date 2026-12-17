# Financial Analyst Agent

[![CI](https://github.com/andresm-data/data-financial_analyst_agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/andresm-data/data-financial_analyst_agent/actions/workflows/ci.yml)

Ask questions in plain English about the annual reports (10-K) of six large US banks, and see where each answer comes from.

**The problem.** A bank's 10-K is a very long document that mixes pages of text with tables of figures. Some questions need the text ("which cyber risks does the bank describe?"), others need an exact number for a year, and many need both. Looking for this by hand is slow, and it is easy to take a figure from the wrong year, the wrong unit or the wrong table.

**The solution.** This project is a local AI agent that first decides what kind of question it got. For text, it searches the 10-K sections and answers from the excerpts it finds. For figures, it writes a SQL query on a small database built from official SEC data. For mixed questions, it does both. Each answer comes with its route, the 10-K sections used and the SQL that ran, so you can check it.

**Who it helps.** Analysts and students who want to explore bank 10-Ks and check the source of what they read.

This is a portfolio project, not investment advice. It runs on your own machine: the language model is served by Ollama, and no API key is needed. Answers can be wrong, so check them against the sources.

## Architecture

```mermaid
flowchart TB
    user([User])

    subgraph service["Service (127.0.0.1 only)"]
        demo["Streamlit demo"]
        api["FastAPI, POST /ask<br/>timeout, disclaimer"]
    end

    subgraph agent["Agent (LangGraph)"]
        classify{"classify"}
        retrieve["retrieve_text<br/>hybrid search + rerank"]
        sql["query_sql<br/>writes one SELECT"]
        validator["SQL validator<br/>+ read-only connection"]
        answer["answer"]
        refuse["refuse<br/>fixed message"]
    end

    subgraph ingest["Ingestion (run once)"]
        edgar[("SEC EDGAR<br/>10-K filings")]
        xbrl[("SEC XBRL<br/>company facts")]
        sections["Risk Factors and MD&A<br/>split into chunks"]
        metrics["6 yearly metrics<br/>per bank"]
    end

    chroma[("Chroma<br/>10-K chunks")]
    duckdb[("DuckDB<br/>financials table")]
    ollama["Ollama<br/>llama3.2:3b"]

    user --> demo --> api --> classify
    classify -- "text, both" --> retrieve
    classify -- numbers --> sql
    classify -- out_of_scope --> refuse
    classify -. "classifier failed" .-> answer
    retrieve -- text --> answer
    retrieve -- both --> sql
    sql --> answer
    sql <--> validator
    retrieve <--> chroma
    validator <--> duckdb
    edgar --> sections --> chroma
    xbrl --> metrics --> duckdb
    classify & sql & answer -.-> ollama
```

- **Routes.** `classify` chooses `text`, `numbers`, `both` or `out_of_scope`. The `both` route runs `retrieve_text` first and `query_sql` after it. If the classifier fails, the flow goes straight to `answer`, which reports the error without calling the model.
- **Protections.** The SQL the model writes goes through a validator (one `SELECT`, nothing that writes or reads files) and runs on a read-only DuckDB connection. The API adds a time limit to each request and a "not investment advice" notice to each answer.
- **Local.** Dotted lines to Ollama are model calls. Embeddings and the reranker also run on your machine.

The graph in detail, with its state, errors and retries: [`docs/agent_graph.md`](docs/agent_graph.md).

## Quick start

**Prerequisites:** Python 3.14, [Poetry](https://python-poetry.org/) 2.x and [Ollama](https://ollama.com/download), running. You also need about 6 GB of free disk space (Python packages, models and data). A GPU is not needed. On Linux, one dependency may be compiled from source, which needs a C/C++ compiler.

From the root of the cloned repo, in four steps (seven commands, plus one variable to set):

**1. Install the project and the demo**

```bash
poetry install --with demo
```

**2. Download the language model** (about 2 GB)

```bash
ollama pull llama3.2:3b
```

**3. Build the data** (`data/` is not in the repo). The SEC asks every client to identify itself, so use your own name and email:

```bash
export SEC_USER_AGENT="Your Name you@example.com"
poetry run run_all        # download the 10-Ks and figures, extract sections, build DuckDB
poetry run chunks         # split the sections into chunks
poetry run index_chunks   # build the Chroma index (about 15 minutes on CPU)
```

**4. Start the API and the demo**, each in its own terminal

```bash
poetry run uvicorn financial_analyst_agent.api:app   # http://127.0.0.1:8000
poetry run streamlit run demo/app.py                 # http://127.0.0.1:8501
```

Open http://127.0.0.1:8501 and try one of the example buttons. The first start of the API downloads the reranker model (about 1 GB). On CPU, an answer can take a few minutes. More about the page: [`docs/demo.md`](docs/demo.md).

You can also keep the settings in a file: copy `src/financial_analyst_agent/.env.example` to `src/financial_analyst_agent/.env` (git ignores it). To run the API and Ollama in containers instead, see [Docker Compose](#docker-compose) and [`docs/docker.md`](docs/docker.md).

## Project status

Ready: the data pipeline, the agent with its four routes, the HTTP API, the Streamlit demo, Docker Compose, the test suite and CI. Coming next in this README: results and known limitations.

## Data

- **Banks:** JPMorgan Chase (JPM), Bank of America (BAC), Citigroup (C), Goldman Sachs (GS), Morgan Stanley (MS) and Truist Financial (TFC).
- **Text:** the 3 most recent 10-K filings of each bank (fiscal years 2023–2025, 18 files) from SEC EDGAR, split into the *Risk Factors* and *Management's Discussion and Analysis* sections.
- **Figures:** `data/processed/finance.duckdb`, one table `financials` with 660 rows: 6 metrics (revenues, net income, assets, liabilities, stockholders' equity, deposits) for fiscal years 2006–2025, from the SEC XBRL "company facts" API. Amounts are in whole US dollars. See [`docs/schema.md`](docs/schema.md).

Nothing under `data/` is versioned. The commands of the [Quick start](#quick-start) rebuild it from scratch.

## How it works

**RAG** (`src/financial_analyst_agent/rag/`)
1. Sections are split into chunks of 1,000 characters (150 overlap). Each chunk starts with `company | FY | section | heading`, so citations show where a sentence comes from.
2. Chunks are embedded with `BAAI/bge-small-en-v1.5` and stored in Chroma (`data/chroma`).
3. A question is filtered by the bank and year it names, then searched with vectors and BM25 together (fused with RRF), and the top 30 candidates are reranked by `BAAI/bge-reranker-base`.
4. `llama3.2:3b` answers in JSON with a quote. The quote is checked against the cited chunk, and the answer is "I do not know" when the reports do not contain it.

**Text-to-SQL** (`src/financial_analyst_agent/sql/`)
1. The prompt includes the schema and the metric names (read at run time from `docs/schema.md` and `config/metrics.yaml`) plus 3 worked examples.
2. `llama3.2:3b` writes the query. `sql/validator.py` then checks it on the sqlglot syntax tree: exactly one SELECT, no DROP/DELETE/UPDATE/INSERT/ATTACH/COPY, no functions that read files, and `LIMIT` 100 at most.
3. The database is opened with `read_only=True` and `enable_external_access=False`.
4. If the query fails, the error is sent back to the model for a corrected query (at most 2 retries). Security rejections are never retried.

## Usage

Each part can also run on its own, without the agent:

```bash
poetry run ask                                        # RAG: 5 sample questions with sources
poetry run python -m financial_analyst_agent.sql.tool # Text-to-SQL: 5 sample questions
poetry run python -m financial_analyst_agent.sql.validator "SELECT * FROM financials"
```

### HTTP API

```bash
poetry run uvicorn financial_analyst_agent.api:app --reload   # http://127.0.0.1:8000/docs
curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Give me the net income Citigroup reported for 2016."}'
curl -s http://127.0.0.1:8000/health
```

`POST /ask` returns the answer, the route, the 10-K sources, the SQL and the latency. The API is local only (127.0.0.1, no authentication, no CORS), opens the database read-only and always runs with human SQL approval off. Details: [`docs/api.md`](docs/api.md).

### Docker Compose

Requirements: Docker with Compose v2 and about 6 GB of disk (API image 1.9 GB, Ollama image, `llama3.2:3b`, embeddings). No API key or `.env` is needed.

```bash
mkdir -p data/chroma data/processed                 # before the first `up`, so they belong to you, not root
docker compose up --build -d                        # api on 127.0.0.1:8000, ollama on 127.0.0.1:11434
docker compose exec ollama ollama pull llama3.2:3b  # once; kept in a named volume
curl -s http://127.0.0.1:8000/health
docker compose down                                 # stops both; keeps data/ and the model volumes
```

`data/` is not in git: a clean clone starts in degraded mode and `/health` lists what is missing in `missing`. Build the data on the host with step 3 of the [Quick start](#quick-start) (after `poetry install`), then `docker compose restart api`. Without Docker, run the API with `poetry run uvicorn financial_analyst_agent.api:app` and a local Ollama. Mounts, first-start times and clean-clone notes: [`docs/docker.md`](docs/docker.md).

## Evaluation and checks

```bash
poetry run pytest                            # unit tests (no network or data needed; see docs/testing.md)
poetry run python scripts/check_sql_safety.py # 40 safety cases for the SQL tool
poetry run python scripts/check_api.py       # starts the API and checks /ask and /health end to end
poetry run rag_eval                          # retrieval hit@5 / MRR and answer grading
poetry run ragas_eval                        # RAGAS faithfulness and answer relevancy (needs `ollama pull qwen2.5:3b`)
poetry run python eval/run_figure_queries.py # rerun the SQL behind the figure answers
```

`eval/questions.csv` holds 45 questions: 25 about text, 15 about figures and 5 control questions. The expected answers of the figure questions come from hand-written SQL (`eval/figure_questions.sql`). These questions are kept out of prompts and test scripts so the measurements stay honest. Results are in [`docs/results.md`](docs/results.md), and the work log with failures and open issues is in [`docs/notes.md`](docs/notes.md).

## Project layout

```
src/financial_analyst_agent/
  config/      companies, RAG parameters, metric names, RAG eval questions
  ingest/      SEC download, HTML to text, 10-K sections, DuckDB load
  rag/         chunking, Chroma index, hybrid search, rerank, chain, evals
  sql/         DuckDB connection, prompt, chain, validator, LangChain tool
  agent/       LangGraph agent: classifier, tools, answer, limits, approval
  api.py       FastAPI app: POST /ask and GET /health
  api_models.py  request and response models of the API
  demo/        API client and example questions of the demo (no Streamlit)
  llm.py       chat model profiles (config/models.yaml)
  embeddings.py
demo/app.py    Streamlit chat page, a client of the API
docs/          schema, results, work notes, Docker, demo
Dockerfile, docker-compose.yml   API image and the api + ollama stack
eval/          evaluation questions and their SQL answers
scripts/       reusable checks (SQL safety, API)
tests/         pytest unit tests
```

## License

MIT. See [LICENSE](LICENSE).
