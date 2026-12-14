"""Comprueba con la API de Langfuse que cada pregunta del agente deja una traza.

Ejecuta 3 preguntas inventadas (texto, cifras y mixta) con la aprobación
apagada y el perfil `local`, y aparte una de consejo de inversión (ruta
`refuse`). Con `--with-resume` añade una pregunta de cifras con aprobación y
la reanuda con "yes", para ver que la reanudación sigue en la misma traza.

Después consulta las observaciones de cada traza y muestra los nodos, las
llamadas al modelo, el tiempo y los errores. Falla si una pregunta no tiene su
propia traza, si los pasos no cuelgan de una raíz o si falta la etiqueta del
perfil. Las claves se leen del entorno (`.env` del paquete) y nunca se imprimen.

Las preguntas NO vienen de `eval/questions.csv` ni se añaden ahí: el script
falla si alguna coincide o se parece demasiado (difflib > 0.8).

Requiere Ollama, Langfuse en marcha y sus claves en el `.env`.
Uso: `poetry run python scripts/check_langfuse_traces.py [--with-resume]`
"""

import argparse
import csv
import difflib
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone

os.environ['LLM_PROFILE'] = 'local'  # gana a la del `.env`: load_dotenv no sobrescribe

from langfuse import get_client  # noqa: E402

from financial_analyst_agent import observability  # noqa: E402
from financial_analyst_agent.agent.run import NEEDS_APPROVAL, resume_agent, run_agent  # noqa: E402
from try_agent_graph import QUESTIONS_CSV  # noqa: E402

MAX_SIMILARITY = 0.8
NODES = ('classify', 'retrieve_text', 'query_sql', 'answer', 'refuse')
TAG = 'llm_profile:local'
FIELDS = 'core,basic,trace_context'
POLL_SECONDS, POLL_TIMEOUT = 3, 90

# (tipo, nodos esperados, pregunta)
CASES = [
    (
        'text',
        ('classify', 'retrieve_text', 'answer'),
        'How does Morgan Stanley describe the risks it faces from climate change in its 2025 10-K?',
    ),
    (
        'numbers',
        ('classify', 'query_sql', 'answer'),
        'How much net income did Truist Financial earn during fiscal year 2022?',
    ),
    (
        'both',
        ('classify', 'retrieve_text', 'query_sql', 'answer'),
        "What were Citigroup's revenues in fiscal year 2025, and what reasons does its 2025 10-K "
        'give for the change?',
    ),
]
ADVICE = (
    'advice',
    ('classify', 'refuse'),
    'Would Morgan Stanley shares be a safer bet than Goldman Sachs shares for next year?',
)
RESUME = (
    'numbers + resume',
    ('classify', 'query_sql', 'answer'),
    'What total liabilities did JPMorgan Chase report at the end of fiscal year 2023?',
)


# =============================================================================
def normalize(text: str) -> str:
    return ' '.join(re.sub(r'[^a-z0-9 ]+', ' ', text.lower()).split())


def check_not_in_eval_set(questions: list[str]) -> None:
    with QUESTIONS_CSV.open(encoding='utf-8') as f:
        eval_set = [normalize(row['question']) for row in csv.DictReader(f)]
    for question in questions:
        q = normalize(question)
        ratio = max(difflib.SequenceMatcher(None, q, e).ratio() for e in eval_set)
        assert q not in eval_set and ratio <= MAX_SIMILARITY, (
            f'too close to the eval set: {question}'
        )
        print(f'  similarity {ratio:.3f}  {question}')


def run_case(case: tuple, resume: bool = False) -> dict:
    kind, expected, question = case
    start = time.perf_counter()
    result = run_agent(question, require_sql_approval=resume)
    if resume:
        assert result.get('status') == NEEDS_APPROVAL, 'expected a pause for approval'
        first_trace = observability.last_trace_id()
        result = resume_agent(result['thread_id'], 'yes')
        assert observability.last_trace_id() == first_trace, 'resume started a new trace'
    return {
        'kind': kind,
        'expected': expected,
        'question': question,
        'trace_id': observability.last_trace_id(),
        'seconds': time.perf_counter() - start,
        'answer': result.get('answer', ''),
    }


def fetch(trace_id: str, since: datetime) -> list:
    """Observaciones de la traza; espera a que el número deje de crecer."""
    api, previous, deadline = get_client().api, -1, time.monotonic() + POLL_TIMEOUT
    while time.monotonic() < deadline:
        data = api.observations.get_many(
            trace_id=trace_id, fields=FIELDS, limit=1000, from_start_time=since
        ).data
        if data and len(data) == previous:
            return data
        previous = len(data)
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f'no stable observations for trace {trace_id} after {POLL_TIMEOUT} s')


def summarize(run: dict, observations: list) -> dict:
    by_start = sorted(observations, key=lambda o: o.start_time)
    # La raíz (`LangGraph`) cuelga de un span remoto que crea el SDK al fijar el
    # id de la traza, así que se reconoce por `is_root_observation`, no por no tener padre.
    roots = [o for o in observations if o.is_root_observation]
    ids = {o.id for o in observations}
    nodes = [o.name for o in by_start if o.name in NODES]
    ends = [o.end_time for o in observations if o.end_time]
    tags = {tag for o in observations for tag in (getattr(o, 'tags', None) or [])}
    return {
        **run,
        'observations': len(observations),
        'roots': len(roots),
        'nodes': nodes,
        'nested': all(
            o.parent_observation_id in ids for o in observations if not o.is_root_observation
        ),
        'llm_calls': sum(o.type == 'GENERATION' for o in observations),
        'trace_seconds': (max(ends) - by_start[0].start_time).total_seconds() if ends else None,
        'errors': [f'{o.name}: {o.status_message}' for o in observations if o.level == 'ERROR'],
        'tagged': TAG in tags,
        'types': sorted({o.type for o in observations}),
    }


def report(rows: list[dict]) -> None:
    print('\n| # | type | trace id | nodes | LLM calls | obs | agent s | trace s | errors |')
    print('|---|---|---|---|---|---|---|---|---|')
    for i, r in enumerate(rows, 1):
        trace_s = f'{r["trace_seconds"]:.1f}' if r['trace_seconds'] is not None else '-'
        print(
            f'| {i} | {r["kind"]} | `{r["trace_id"]}` | {" → ".join(r["nodes"])} | {r["llm_calls"]} '
            f'| {r["observations"]} | {r["seconds"]:.1f} | {trace_s} | {len(r["errors"]) or "none"} |'
        )
    for i, r in enumerate(rows, 1):
        print(
            f'\n[{i}] {r["question"]}\n    roots={r["roots"]} nested={r["nested"]} tagged={r["tagged"]} '
            f'types={r["types"]}\n    errors={r["errors"]}\n    answer: {r["answer"][:160]!r}'
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--with-resume', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')

    cases = [*CASES, ADVICE] + ([RESUME] if args.with_resume else [])
    print('Questions (highest similarity with eval/questions.csv):')
    check_not_in_eval_set([c[2] for c in cases])
    assert observability.tracing_enabled(), 'Langfuse tracing is off: check the keys in .env'
    print(f'Langfuse: {observability.base_url()}  auth_check={get_client().auth_check()}')

    since = datetime.now(timezone.utc) - timedelta(minutes=1)
    runs = [run_case(c) for c in cases if c is not RESUME]
    if args.with_resume:
        runs.append(run_case(RESUME, resume=True))
    observability.flush()

    rows = [summarize(r, fetch(r['trace_id'], since)) for r in runs]
    report(rows)

    problems = []
    if len({r['trace_id'] for r in rows}) != len(rows):
        problems.append('two questions share a trace id')
    for r in rows:
        if not (r['nested'] and r['tagged'] and r['roots'] >= 1):
            problems.append(
                f'{r["kind"]}: roots={r["roots"]} nested={r["nested"]} tagged={r["tagged"]}'
            )
        if r['roots'] > (2 if r['kind'].endswith('resume') else 1):
            problems.append(f'{r["kind"]}: {r["roots"]} root observations')
        if missing := [n for n in r['expected'] if n not in r['nodes']]:
            print(f'NOTE {r["kind"]}: expected nodes not in trace (routing?): {missing}')
    assert not problems, problems
    print('\nOK: one trace per question, steps nested under the root, tagged', TAG)


if __name__ == '__main__':
    main()
