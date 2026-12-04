# Agent graph design

Planned LangGraph graph for the Financial Analyst Agent (design of 25 Nov). The
compiled graph is under "Compiled graph" below. Solid arrows are fixed edges, dashed
arrows are conditional edges. Each dashed label is the route name the classifier
returns, except `error` (added on 30 Nov), which is used when `classify` fails.

```mermaid
flowchart TD
    start([START])
    classify(classify)
    retrieve_text(retrieve_text)
    query_sql(query_sql)
    answer(answer)
    refuse(refuse)
    finish([END])

    start --> classify
    classify -. text .-> retrieve_text
    classify -. both .-> retrieve_text
    classify -. numbers .-> query_sql
    classify -. out_of_scope .-> refuse
    classify -. error .-> answer
    retrieve_text -. text .-> answer
    retrieve_text -. both .-> query_sql
    query_sql --> answer
    answer --> finish
    refuse --> finish
```

Rendered image (for viewers without Mermaid support): [agent_graph.png](agent_graph.png).
Regenerate it after changing the diagram with
`mmdc -i docs/agent_graph.md -o docs/agent_graph.png` (the output file gets a `-1` suffix; rename it).

Routes: `text`, `numbers`, `both`, `out_of_scope`. The classifier must return these
exact strings. `retrieve_text` has a conditional edge too: it goes to `query_sql`
only when `route == "both"`, otherwise to `answer`.

`error` is not a route: it is not in `ROUTES`, so the model cannot choose it. It is the
edge `route_after_classify` takes when `classify` fails. That function checks the
error first, because a failed `classify` leaves no route.

## Planned state

| Field | Meaning |
|---|---|
| `question` | The user's question, as asked. |
| `require_sql_approval` | Whether `query_sql` must ask for approval, set by `run_agent`. It is in the state, so it is saved in the checkpoint and not lost on resume. |
| `route` | One of `text`, `numbers`, `both`, `out_of_scope`, set by `classify`. |
| `route_reason` | One sentence from `classify` on why it chose the route, for debugging and evaluation. |
| `sources` | Cited 10-K chunks (company, year, section) from `retrieve_text`; empty if none. |
| `sql` | The DuckDB query `query_sql` ran (after validation and any repair). |
| `rows` | Rows returned by that query; empty on error or no match. |
| `sql_attempts` | How many SQL attempts `answer_with_sql` used (1 to 3, counting repairs), set by `query_sql`. Only for measurement (`eval/run_benchmark.py` derives the failed attempts from it); no node reads it, so it does not change the agent's behavior. |
| `answer` | Final text written by `answer` or `refuse`. |
| `error` | List of node failures (`NodeFailure`: `node`, `cause`, `hint`), empty if nothing failed. LangGraph adds up the items from every node (`operator.add` reducer), so two failures on the `both` route are both kept. It only holds fixed, user-safe texts; exception details go to the log. `answer` must report them, not hide them. |

## Node to code mapping

The graph is built in `src/financial_analyst_agent/agent/graph.py` (`build_graph()`
compiles it once). The state is `AgentState` in
`src/financial_analyst_agent/agent/state.py` (`TypedDict`, `total=False`, the fields above).

| Node | Code | Status |
|---|---|---|
| `classify` | `src/financial_analyst_agent/agent/classifier.py`: `classify(state)` returns `route` and `route_reason`; `RouteDecision` and `ROUTES` in `src/financial_analyst_agent/agent/schemas.py` | Done (26 Nov, structured output with `json_schema`) |
| `retrieve_text` | `src/financial_analyst_agent/agent/tools.py`: `retrieve_text(state)` uses the RAG chain's `default_retriever` (hybrid search + rerank, k=5) and writes `sources` (company, year, section, source file, text). It only retrieves; it does not answer | Done (27 Nov) |
| `query_sql` | `src/financial_analyst_agent/agent/tools.py`: `query_sql(state)` calls `sql/tool.py` `answer_with_sql(question)` unchanged and writes `sql`, `rows`, `sql_attempts` and, if the tool returned an error, `error`. Before anything else, it asks for approval if it is turned on (see "Human approval") | Done (27 Nov, approval 1 Dec) |
| `answer` | `src/financial_analyst_agent/agent/answer.py`: `answer(state)` makes one model call with the 10-K excerpts and/or SQL rows. Rules: the RAG chain's strict `SYSTEM_RULES` unchanged, plus citing sources and US dollar units. Ends with a `Sources:` block built in code. With no context (or only an error) it returns a fixed message without calling the model. One more rule: no investment advice. If one part failed, see "Errors and limits" | Done (27 Nov, errors and advice rule 30 Nov) |
| `refuse` | `src/financial_analyst_agent/agent/refuse.py`: `refuse(state)` returns a fixed message (`refuse_message()`) without calling the model: no advice or predictions, plus an offer of facts. The metrics in the offer come from `config/metrics.yaml`. `route_reason` goes to the log only | Done (30 Nov) |

`run_agent(question)` in `src/financial_analyst_agent/agent/run.py` is the entry
point. It applies the step limit and returns the final state with `answer`, or asks for
approval. `resume_agent(thread_id, decision)` continues a paused run (see "Human approval").

All model calls use the local Ollama model through
`src/financial_analyst_agent/llm.py` (`get_llm`). End-to-end check:
`poetry run python scripts/try_agent_graph.py`.

## Errors and limits

Constants and the exception list are in `src/financial_analyst_agent/agent/limits.py`;
error capture and user messages are in `errors.py`.

- **Step limit.** `RECURSION_LIMIT = 10`; the longest route (`both`) uses 4 steps. On
  `GraphRecursionError`, `run_agent` returns a fixed message.
- **One retry.** `classify`, `retrieve_text`, `query_sql` and `answer` use LangGraph's
  `RetryPolicy(max_attempts=2)`. Only temporary infrastructure failures are retried:

  | Source | Retried |
  |---|---|
  | Ollama | `ConnectionError`, `TimeoutError`, httpx `TimeoutException`, `NetworkError` and `RemoteProtocolError`, and Ollama 5xx responses |
  | Chroma | `chromadb.errors.InternalError` |
  | DuckDB | `ConnectionException`, `IOException` |

  Never retried: programming errors, output that cannot be parsed, missing files,
  `UnsafeSQLError` and SQL errors. The SQL tool returns SQL errors (after its own 2
  retries) instead of raising them. It also returns DuckDB errors raised while opening
  the database, so those use its 3 attempts and are not retried by the graph.
- **Ollama timeout.** `get_llm` (also used by the RAG and SQL chains) stops after 300 s
  without data from Ollama, or 10 s without a connection. It limits the silence between
  streamed tokens, not the whole call. On CPU, the longest wait for a first token was
  92 s for `answer` and 130 s for a 2579-token prompt; a full 4096-token window is
  estimated at about 205 s. With the retry, a node whose first model call hangs fails
  after about 10 minutes.
- **Error capture.** `guard` wraps those four nodes. It lets a retryable error through
  while a retry is left, then stores the final error in `error`. LangGraph's
  `error_handler` is not used: after it runs, the failed node's edges are not followed,
  so the graph would end without reaching `answer`.
- **Empty index.** Chroma creates a missing index folder without an error. When it
  first opens the index, `retrieve_text` counts the chunks in the whole collection. If
  there are none, it reports that the index is empty (no retry). A search with no
  matches is not an error, for example when the year is not indexed.
- **What `answer` does.** With no context and an error, it returns a fixed message and
  does not call the model. If only one part failed, it answers with the rest and the
  code adds a fixed note. In that case, the code also replaces the model's text with
  "I do not know" if it has a figure, a `Company | FY | Section` citation or a
  `financials table` citation that is not in the context.
- **Model calls per question.** At most 5 without infrastructure failures (1 `classify`
  + 3 SQL attempts + 1 `answer`). At most 10 in the worst case (2 + 6 + 2), when every
  node fails on its last call and is retried. Failed calls are counted.

## Human approval

Optional, and off by default: `require_sql_approval: false` in
`src/financial_analyst_agent/config/agent.yaml`. Runs of the 40 questions are
unattended. `run_agent(question, require_sql_approval=True)` overrides it for one run.
The code is in `src/financial_analyst_agent/agent/approval.py`.

- **Where it pauses.** `query_sql` calls `interrupt()` first, before any model call or
  SQL. On resume, LangGraph runs the node again from the start. A pause after the SQL
  was generated could run a different query from the approved one. On the `both` route,
  `retrieve_text` has already finished and is not repeated.
- **Contract.** When paused, `run_agent` returns `status` (`"needs_approval"`),
  `thread_id`, `question` and `message`, with no `answer`. Otherwise it returns the final
  state, with no `status`. Each run has its own `thread_id`.
- **Resume.** `resume_agent(thread_id, decision)` uses `Command(resume=...)`. Only "yes"
  approves (any case, outer spaces ignored); anything else rejects. The decision is sent
  as "yes" or "no", because LangGraph gives `None` and dictionaries a special meaning.
  If no approval is pending for that id, it returns a fixed message and runs nothing:
  with an unknown id, LangGraph would start a new, empty run.
- **If rejected.** The SQL tool is not called. `query_sql` adds an item to `error`, and
  `answer` says that the query was not run because it was not approved. On the `both`
  route it still answers from the text, with that note.
- **Exceptions.** `interrupt()` pauses by raising `GraphInterrupt`, a subclass of
  `Exception`. `guard` re-raises it (`except GraphBubbleUp`) before its general
  `except`, and it is never retried. A retry after a "yes" keeps the approval.
- **Direct use of the graph.** `build_graph()` needs a `thread_id` in the config. If the
  state has no `require_sql_approval`, `query_sql` reads `agent.yaml`.

Limitations:

- The pause approves the intention, not the query: **the SQL is not shown**, because it
  is generated after approval. The validator and the read-only connection still apply.
- `MemorySaver` keeps every checkpoint in memory while the process is alive. Paused runs
  are lost when it stops, they cannot be resumed from another process, and memory grows
  with each question.

`tests/test_agent_approval.py` covers this with mocks. To check it with the real model:
`poetry run python scripts/try_agent_approval.py`.

## Compiled graph

Generated on 30 Nov with `build_graph().get_graph().draw_mermaid()`. The edges out of
`retrieve_text` use the route names as keys (`RETRIEVE_TARGETS`), so they carry the
same `text` and `both` labels as the design:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	classify(classify)
	retrieve_text(retrieve_text)
	query_sql(query_sql)
	refuse(refuse)
	answer(answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify;
	classify -. &nbsp;error&nbsp; .-> answer;
	classify -. &nbsp;numbers&nbsp; .-> query_sql;
	classify -. &nbsp;out_of_scope&nbsp; .-> refuse;
	classify -. &nbsp;both&nbsp; .-> retrieve_text;
	query_sql --> answer;
	retrieve_text -. &nbsp;text&nbsp; .-> answer;
	retrieve_text -. &nbsp;both&nbsp; .-> query_sql;
	answer --> __end__;
	refuse --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Differences from the design above (drawing only; the behaviour matches the design
and is tested in `tests/test_agent_graph.py`, which also checks that the Mermaid above
matches the compiled graph):

- `classify → retrieve_text` shows only the `both` label. The `text` and `both`
  routes go to the same node, and the drawing keeps one label per pair of nodes. This
  is a limit of LangGraph's drawing, not of the graph.
- `START`/`END` are drawn as `__start__`/`__end__`.

## Design notes

- **Investment advice is out of scope.** Questions such as "Should I buy JPM stock?"
  are classified as `out_of_scope` and go to `refuse`. The agent reports what the
  10-K filings say; it does not recommend buying or selling.
- **Failures reach `answer` with the error.** If a node fails, it writes a fixed
  message to `error`. The graph continues to `answer`, which says what failed and
  never fills the gap with made-up numbers. A failed `classify` goes straight there.
