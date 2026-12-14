"""Mide latencia y tokens del agente completo (`run_agent`) por pregunta.

Ejecuta cada pregunta de `eval/questions.csv` con `run_agent`, tal como está:
aprobación humana apagada, temperatura del perfil (0 en todos) y
`recursion_limit` = `RECURSION_LIMIT` (10). Por defecto usa los ids 1-40 (los
que tienen `expected_route`); las 5 `control` (41-45) solo con `--ids`.

Medición:
- `time_s`: `time.perf_counter` alrededor de `run_agent`, una pregunta entera.
  Antes del bucle se hace una pregunta de calentamiento (no está en el CSV ni
  se guarda) para que la carga del modelo en Ollama, de Chroma y del reranker
  no cuente en la primera pregunta.
- Tokens: `TokenCounter`, un `UsageMetadataCallbackHandler` de langchain-core
  que, además, cuenta las llamadas al modelo. Se registra con
  `register_configure_hook`, como `get_usage_metadata_callback`, así que recoge
  todas las llamadas dentro del grafo (clasificador, SQL con sus reintentos y
  respuesta). Si alguna llamada no devuelve `usage_metadata` (p. ej. porque
  falló), no se inventa nada: la fila lleva `tokens_incomplete = true`.
- Costo (`cost_usd`): tokens de entrada y de salida por su precio de lista
  por millón (`financial_analyst_agent.pricing`, precios en
  config/pricing.yaml con su URL y fecha). Sin descuento por caché: es una cota
  superior. Los modelos locales cuestan 0 (`free: true`; sin electricidad ni
  hardware). Un modelo sin precio detiene el script antes de empezar. En una
  fila con `tokens_incomplete`, el costo solo cubre las llamadas con uso.
  `--max-cost-usd` (1.00 por defecto) detiene la corrida cuando el costo
  acumulado (incluidas las filas ya guardadas, con `--resume`) lo supera, y lo
  anota en el .meta.json. El calentamiento no cuenta.
  `--recompute-costs CSV` recalcula `cost_usd` de un CSV ya guardado con los
  precios actuales, sin ejecutar el agente.
- Errores. En este agente el modelo no elige herramientas ni sus argumentos
  libremente: el grafo fija el orden y el modelo solo produce la ruta (salida
  estructurada) y el SQL. Por eso los contadores son:
  - `bad_args`: fallos de salida estructurada del modelo, es decir, la salida
    del clasificador no cumple el esquema `RouteDecision` o la ruta no es una
    de `ROUTES`. Se lee del estado: un error de `classify` con la causa
    "the type of question could not be determined" (`errors.UNCLEAR`). El
    grafo no reintenta estos fallos (`limits.py`: con temperatura 0 saldría lo
    mismo), así que cada ocurrencia es 0 o 1 por pregunta.
  - `bad_sql`: intentos de SQL fallidos, rechazados por el validador
    (`UnsafeSQLError`, `InvalidSQLError`) o con error al ejecutarse en DuckDB.
    `sql_attempts` es el total de intentos (1 a 3, de `answer_with_sql`, campo
    `sql_attempts` del estado). Si la herramienta terminó con error, fallaron
    todos; si no, todos menos el último. Sin SQL (ruta `text`), ambos son 0.
  - `wrong_route`: 1 si `route` no coincide con `expected_route` y 0 si
    coincide. Si no hubo ruta por un error, cuenta como 1. Vacío en las
    preguntas sin `expected_route` (las `control`), que no suman.
  Al final se imprime un resumen de todo el CSV (con las filas de un
  `--resume`): latencia media, mediana y p95, tokens, costo y errores. También
  queda en el .meta.json.
- Langfuse va apagado (LANGFUSE_TRACING_ENABLED=false) para no medir su
  sobrecarga; `--trace` lo enciende y guarda el id de cada traza en el .meta.json.

Cada pregunta va en un try/except: un fallo se registra en `error` y la
corrida sigue. Cada fila se escribe en cuanto termina su pregunta, así que una
caída no pierde lo ya medido; `--resume` salta los ids que ya están en el CSV.
Además se escribe `<salida>.meta.json` (fecha, commit, perfil, modelo,
temperatura, recursion_limit, preguntas y versión de los precios).

`contexts_json` guarda el texto de los fragmentos recuperados y `sources` su
empresa, año y sección: RAGAS los necesita para medir la fidelidad.

La clave de la API nunca se lee ni se escribe aquí: la usa `llm.get_llm`.

Uso:
    poetry run python eval/run_benchmark.py --profile local --output eval/results/local.csv
    poetry run python eval/run_benchmark.py --profile local --ids 1,14,26,33 \\
        --output eval/results/dev/local_smoke.csv
    poetry run python eval/run_benchmark.py --recompute-costs eval/results/api.csv
"""

import argparse
import csv
import json
import logging
import os
import statistics
import subprocess
import sys
import threading
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tracers.context import register_configure_hook

from financial_analyst_agent.pricing import PricingError, cost_usd, model_prices, pricing_version

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_CSV = ROOT / 'eval' / 'questions.csv'
DEFAULT_IDS = list(range(1, 41))  # las 40 con `expected_route`
DEFAULT_MAX_COST_USD = 1.00

# Pregunta de calentamiento: no está en el CSV y su resultado no se guarda.
WARMUP_QUESTION = 'In one sentence, what is a 10-K annual report?'

COLUMNS = [
    'id',
    'type',
    'question',
    'expected_route',
    'route',
    'answer',
    'sql',
    'sources',
    'contexts_json',
    'time_s',
    'llm_calls',
    'input_tokens',
    'output_tokens',
    'total_tokens',
    'cost_usd',
    'tokens_incomplete',
    'error',
    'bad_args',
    'bad_sql',
    'sql_attempts',
    'wrong_route',
    'profile',
    'model',
]

logger = logging.getLogger('run_benchmark')


# =============================================================================
class TokenCounter(UsageMetadataCallbackHandler):
    """Suma los tokens de todas las llamadas al modelo y cuenta las llamadas.

    `usage_metadata` (por modelo) lo llena la clase de langchain-core; aquí se
    suma además el total y se cuenta cuántas llamadas empezaron, cuántas
    trajeron uso y cuántas fallaron.
    """

    def __init__(self) -> None:
        super().__init__()
        self._count_lock = threading.Lock()
        self.calls = 0
        self.calls_with_usage = 0
        self.failed_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def on_chat_model_start(
        self, serialized: dict, messages: list, *, run_id: UUID, **kwargs: Any
    ) -> None:
        with self._count_lock:
            self.calls += 1

    def on_llm_start(self, serialized: dict, prompts: list, *, run_id: UUID, **kwargs: Any) -> None:
        with self._count_lock:
            self.calls += 1

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        super().on_llm_end(response, **kwargs)
        generation = (
            response.generations[0][0] if response.generations and response.generations[0] else None
        )
        usage = (
            getattr(generation.message, 'usage_metadata', None)
            if isinstance(generation, ChatGeneration)
            else None
        )
        if not usage:
            return
        with self._count_lock:
            self.calls_with_usage += 1
            self.input_tokens += usage.get('input_tokens', 0)
            self.output_tokens += usage.get('output_tokens', 0)
            self.total_tokens += usage.get('total_tokens', 0)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        with self._count_lock:
            self.failed_calls += 1

    @property
    def incomplete(self) -> bool:
        """True si alguna llamada no trajo uso (falló o el proveedor no lo dio)."""
        return self.calls_with_usage != self.calls


# Una sola variable y un solo hook por proceso: cada pregunta pone su contador.
_counter_var: ContextVar[TokenCounter | None] = ContextVar('benchmark_token_counter', default=None)
register_configure_hook(_counter_var, inheritable=True)


def counting():
    """Context manager: un `TokenCounter` nuevo activo para las llamadas de dentro."""

    class _Counting:
        def __enter__(self) -> TokenCounter:
            self.counter = TokenCounter()
            self.token = _counter_var.set(self.counter)
            return self.counter

        def __exit__(self, *exc) -> None:
            _counter_var.reset(self.token)

    return _Counting()


# =============================================================================
def parse_ids(text: str | None) -> list[int]:
    """'1,14,26-28' -> [1, 14, 26, 27, 28]. Sin texto: los ids por defecto."""
    if not text:
        return list(DEFAULT_IDS)
    ids: list[int] = []
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            start, end = (int(x) for x in part.split('-', 1))
            ids.extend(range(start, end + 1))
        elif part:
            ids.append(int(part))
    return list(dict.fromkeys(ids))


def load_questions(ids: list[int], path: Path = QUESTIONS_CSV) -> list[dict]:
    """Filas del CSV con esos ids, en el orden pedido. Falla si falta alguno."""
    with path.open(encoding='utf-8') as f:
        rows = {int(row['id']): row for row in csv.DictReader(f)}
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f'ids not in {path.name}: {missing}')
    return [rows[i] for i in ids]


def read_rows(path: Path) -> list[dict]:
    """Filas de un CSV de este script; falla si las columnas son otras."""
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise SystemExit(f'{path} has other columns than this script; use a new --output')
        return list(reader)


def done_ids(path: Path) -> set[int]:
    """Ids ya guardados en el CSV de salida (para `--resume`)."""
    return {int(row['id']) for row in read_rows(path)} if path.exists() else set()


def row_cost(row: dict) -> float:
    """`cost_usd` de una fila con los precios actuales (lanza PricingError si no hay precio)."""
    return round(cost_usd(row['model'], int(row['input_tokens']), int(row['output_tokens'])), 8)


def recompute_costs(path: Path) -> float:
    """Reescribe `cost_usd` de cada fila con los precios actuales; devuelve el total."""
    rows = read_rows(path)
    for row in rows:
        row['cost_usd'] = row_cost(row)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    meta_path = path.with_name(path.name + '.meta.json')
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        meta['pricing_version'] = pricing_version()
        meta['costs_recomputed_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
        write_meta(meta_path, meta)
    return sum(row['cost_usd'] for row in rows)


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return f'{sha}-dirty' if dirty else sha
    except OSError, subprocess.CalledProcessError:
        return 'unknown'


# =============================================================================
def error_text(state: dict) -> str:
    """Errores de la ejecución como texto fijo: `nodo: causa; ...` (sin mensajes internos)."""
    from financial_analyst_agent.agent.run import (
        NEEDS_APPROVAL,
        RECURSION_MESSAGE,
        UNEXPECTED_MESSAGE,
    )

    items = [f'{e["node"]}: {e["cause"]}' for e in state.get('error') or []]
    if state.get('status') == NEEDS_APPROVAL:
        items.append('run: stopped waiting for approval')
    if state.get('answer') == RECURSION_MESSAGE:
        items.append('run: step limit reached')
    if state.get('answer') == UNEXPECTED_MESSAGE:
        items.append('run: unexpected error')
    return '; '.join(items)


def error_counts(state: dict, expected_route: str) -> dict:
    """`bad_args`, `bad_sql`, `sql_attempts` y `wrong_route` (definiciones en el docstring)."""
    from financial_analyst_agent.agent.errors import UNCLEAR

    errors = state.get('error') or []
    attempts = int(state.get('sql_attempts') or 0)
    sql_failed = any(e['node'] == 'query_sql' for e in errors)
    route = state.get('route') or ''
    return {
        'bad_args': sum(e['node'] == 'classify' and e['cause'] == UNCLEAR[0] for e in errors),
        'bad_sql': attempts if sql_failed else max(attempts - 1, 0),
        'sql_attempts': attempts,
        'wrong_route': '' if not expected_route else int(route != expected_route),
    }


def sources_json(state: dict) -> str:
    return json.dumps(
        [
            {
                'company': s.get('company'),
                'fiscal_year': s.get('fiscal_year'),
                'section': s.get('section'),
            }
            for s in state.get('sources') or []
        ],
        ensure_ascii=False,
    )


def contexts_json(state: dict) -> str:
    return json.dumps([s.get('text') for s in state.get('sources') or []], ensure_ascii=False)


def run_question(row: dict, run_agent, recursion_limit: int) -> dict:
    """Ejecuta una pregunta y devuelve su fila; nunca lanza una excepción."""
    state: dict = {}
    error = ''
    with counting() as counter:
        start = time.perf_counter()
        try:
            state = run_agent(
                row['question'], recursion_limit=recursion_limit, require_sql_approval=False
            )
            error = error_text(state)
        except Exception as exc:  # run_agent no debería lanzar, pero la corrida sigue igual
            logger.exception('Question %s failed', row['id'])
            error = f'exception: {type(exc).__name__}'
        elapsed = time.perf_counter() - start

    return {
        'id': row['id'],
        'type': row['type'],
        'question': row['question'],
        'expected_route': row.get('expected_route') or '',
        'route': state.get('route') or '',
        'answer': state.get('answer') or '',
        'sql': state.get('sql') or '',
        'sources': sources_json(state),
        'contexts_json': contexts_json(state),
        'time_s': round(elapsed, 3),
        'llm_calls': counter.calls,
        'input_tokens': counter.input_tokens,
        'output_tokens': counter.output_tokens,
        'total_tokens': counter.total_tokens,
        'tokens_incomplete': counter.incomplete,
        'error': error,
        **error_counts(state, row.get('expected_route') or ''),
    }


def append_row(path: Path, row: dict) -> None:
    """Añade una fila y la lleva al disco en el momento (con cabecera si el archivo es nuevo)."""
    new = not path.exists()
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def run_loop(
    pending: list[dict], run_one, save, max_cost_usd: float, spent: float = 0.0
) -> tuple[int, float, str | None]:
    """Ejecuta las preguntas con tope de costo; devuelve (ejecutadas, costo acumulado, motivo de parada).

    El tope se comprueba antes de cada pregunta: la que lo supera se guarda
    entera y la corrida se detiene antes de la siguiente.
    """
    executed = 0
    for n, question in enumerate(pending, 1):
        if spent > max_cost_usd:
            return (
                executed,
                spent,
                (
                    f'max cost reached: {spent:.6f} USD > {max_cost_usd} USD, '
                    f'stopped before id {question["id"]}'
                ),
            )
        row = run_one(question)
        row['cost_usd'] = row_cost(row)
        spent += row['cost_usd']
        executed += 1
        save(row, n)
    return executed, spent, None


def percentile(values: list[float], q: float) -> float:
    """Percentil con interpolación lineal (como numpy por defecto)."""
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)


def summarize(rows: list[dict]) -> dict:
    """Resumen de una corrida a partir de sus filas (las del CSV, como texto o no)."""
    if not rows:
        return {'questions': 0}
    times = [float(r['time_s']) for r in rows]
    tokens = [int(r['total_tokens']) for r in rows]
    costs = [float(r['cost_usd']) for r in rows]
    n = len(rows)

    def total(col: str) -> int:
        return sum(int(r[col]) for r in rows if str(r[col]) != '')

    return {
        'questions': n,
        'latency_s': {
            'mean': round(statistics.mean(times), 2),
            'median': round(statistics.median(times), 2),
            'p95': round(percentile(times, 0.95), 2),
        },
        'tokens': {
            'total': sum(tokens),
            'mean': round(sum(tokens) / n, 1),
            'input_total': total('input_tokens'),
            'output_total': total('output_tokens'),
        },
        'cost_usd': {'total': round(sum(costs), 8), 'per_question': round(sum(costs) / n, 8)},
        'llm_calls': total('llm_calls'),
        'rows_tokens_incomplete': sum(str(r['tokens_incomplete']) == 'True' for r in rows),
        'rows_with_error': sum(bool(r['error']) for r in rows),
        'bad_args': total('bad_args'),
        'bad_sql': total('bad_sql'),
        'sql_attempts': total('sql_attempts'),
        'wrong_route': total('wrong_route'),
        'routed_questions': sum(str(r['wrong_route']) != '' for r in rows),
    }


def print_summary(summary: dict) -> None:
    if not summary['questions']:
        print('Summary: no questions run')
        return
    lat, tok, cost = summary['latency_s'], summary['tokens'], summary['cost_usd']
    print('\n=== Summary ===')
    print(f'questions run:   {summary["questions"]}')
    print(
        f'latency (s):     mean {lat["mean"]:.1f}  median {lat["median"]:.1f}  p95 {lat["p95"]:.1f}'
    )
    print(
        f'tokens:          total {tok["total"]}  mean {tok["mean"]:.0f}  '
        f'(input {tok["input_total"]}, output {tok["output_total"]}, {summary["llm_calls"]} model calls)'
    )
    print(
        f'cost (USD):      total {cost["total"]:.6f}  per question {cost["per_question"]:.6f}  (list price, upper bound)'
    )
    print(
        f'tokens incomplete rows: {summary["rows_tokens_incomplete"]}   rows with error: {summary["rows_with_error"]}'
    )
    print(
        f'bad_args: {summary["bad_args"]}   bad_sql: {summary["bad_sql"]} of {summary["sql_attempts"]} SQL attempts   '
        f'wrong_route: {summary["wrong_route"]} of {summary["routed_questions"]}'
    )


# =============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--profile', help='perfil de config/models.yaml (local o api)')
    parser.add_argument('--output', type=Path, help='CSV de salida')
    parser.add_argument('--ids', help='ids a ejecutar, p. ej. 1,14,26-28 (por defecto 1-40)')
    parser.add_argument(
        '--resume', action='store_true', help='salta los ids que ya están en --output'
    )
    parser.add_argument(
        '--trace', action='store_true', help='envía trazas a Langfuse (apagado por defecto)'
    )
    parser.add_argument(
        '--max-cost-usd',
        type=float,
        default=DEFAULT_MAX_COST_USD,
        help=f'tope de costo acumulado en USD (por defecto {DEFAULT_MAX_COST_USD:.2f})',
    )
    parser.add_argument(
        '--recompute-costs',
        type=Path,
        metavar='CSV',
        help='recalcula cost_usd de un CSV guardado y termina, sin ejecutar el agente',
    )
    args = parser.parse_args(argv)
    if not args.recompute_costs and not (args.profile and args.output):
        parser.error('--profile and --output are required (unless --recompute-costs)')
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    if args.recompute_costs:
        try:
            total = recompute_costs(args.recompute_costs)
        except PricingError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f'cost_usd recomputed with pricing version {pricing_version()}: total {total:.6f} USD'
        )
        return

    # Antes de importar el agente: `load_dotenv` no sobrescribe variables ya puestas.
    os.environ['LLM_PROFILE'] = args.profile
    if not args.trace:
        os.environ['LANGFUSE_TRACING_ENABLED'] = 'false'

    from financial_analyst_agent import observability
    from financial_analyst_agent.agent.limits import RECURSION_LIMIT
    from financial_analyst_agent.agent.run import run_agent
    from financial_analyst_agent.llm import profile_settings

    settings = profile_settings(args.profile)
    try:
        model_prices(settings['model'])  # sin precio, falla antes de gastar nada
    except PricingError as exc:
        raise SystemExit(str(exc)) from exc
    output: Path = args.output
    meta_path = output.with_name(output.name + '.meta.json')
    if output.exists() and not args.resume:
        raise SystemExit(f'{output} already exists; use --resume or another --output')
    output.parent.mkdir(parents=True, exist_ok=True)

    questions = load_questions(parse_ids(args.ids))
    previous = read_rows(output) if args.resume and output.exists() else []
    skip = {int(row['id']) for row in previous}
    spent = sum(float(row['cost_usd'] or 0) for row in previous)
    pending = [q for q in questions if int(q['id']) not in skip]

    meta = {
        'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'commit': git_commit(),
        'profile': args.profile,
        'provider': settings['provider'],
        'model': settings['model'],
        'temperature': settings['temperature'],
        'recursion_limit': RECURSION_LIMIT,
        'require_sql_approval': False,
        'trace': args.trace,
        'pricing_version': pricing_version(),
        'max_cost_usd': args.max_cost_usd,
        'questions_csv': str(QUESTIONS_CSV.relative_to(ROOT)),
        'n_questions': len(questions),
        'ids': [int(q['id']) for q in questions],
        'resumed_skipped_ids': sorted(skip),
        'warmup_question': WARMUP_QUESTION,
        'trace_ids': {},
        'stopped_reason': None,
    }
    write_meta(meta_path, meta)

    print(
        f'profile={args.profile} model={settings["model"]} questions={len(pending)} '
        f'(skipped {len(skip)}) output={output}'
    )
    print('Warm-up (not saved)...', flush=True)
    warm = time.perf_counter()
    run_agent(WARMUP_QUESTION, recursion_limit=RECURSION_LIMIT, require_sql_approval=False)
    print(f'  warm-up took {time.perf_counter() - warm:.1f} s')

    def save(row: dict, n: int) -> None:
        append_row(output, row)
        if args.trace:
            meta['trace_ids'][row['id']] = observability.last_trace_id()
            write_meta(meta_path, meta)
        print(
            f'[{n}/{len(pending)}] id={row["id"]} route={row["route"] or "-"} '
            f'time={row["time_s"]:.1f}s calls={row["llm_calls"]} tokens={row["total_tokens"]} '
            f'cost={row["cost_usd"]:.6f}'
            f'{" (incomplete)" if row["tokens_incomplete"] else ""} error={row["error"] or "-"}',
            flush=True,
        )

    def run_one(question: dict) -> dict:
        row = run_question(question, run_agent, RECURSION_LIMIT)
        row.update(profile=args.profile, model=settings['model'])
        return row

    executed, spent, meta['stopped_reason'] = run_loop(
        pending, run_one, save, args.max_cost_usd, spent
    )
    if meta['stopped_reason']:
        print(f'STOP: {meta["stopped_reason"]}')

    meta['finished_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    meta['n_executed'] = executed
    meta['cost_usd_total'] = round(spent, 8)
    meta['summary'] = summarize(read_rows(output)) if output.exists() else {'questions': 0}
    write_meta(meta_path, meta)
    print_summary(meta['summary'])
    observability.flush()


# =============================================================================
if __name__ == '__main__':
    main(sys.argv[1:])
