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
- Langfuse va apagado (LANGFUSE_TRACING_ENABLED=false) para no medir su
  sobrecarga; `--trace` lo enciende y guarda el id de cada traza en el .meta.json.

Cada pregunta va en un try/except: un fallo se registra en `error` y la
corrida sigue. Cada fila se escribe en cuanto termina su pregunta, así que una
caída no pierde lo ya medido; `--resume` salta los ids que ya están en el CSV.
Además se escribe `<salida>.meta.json` (fecha, commit, perfil, modelo,
temperatura, recursion_limit, preguntas).

`contexts_json` guarda el texto de los fragmentos recuperados y `sources` su
empresa, año y sección: RAGAS los necesita para medir la fidelidad.

La clave de la API nunca se lee ni se escribe aquí: la usa `llm.get_llm`.

Uso:
    poetry run python eval/run_benchmark.py --profile local --output eval/results/local.csv
    poetry run python eval/run_benchmark.py --profile local --ids 1,14,26,33 \\
        --output eval/results/dev/local_smoke.csv
"""
import argparse
import csv
import json
import logging
import os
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

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_CSV = ROOT / 'eval' / 'questions.csv'
DEFAULT_IDS = list(range(1, 41))  # las 40 con `expected_route`

# Pregunta de calentamiento: no está en el CSV y su resultado no se guarda.
WARMUP_QUESTION = 'In one sentence, what is a 10-K annual report?'

COLUMNS = [
    'id', 'type', 'question', 'expected_route', 'route', 'answer', 'sql', 'sources',
    'contexts_json', 'time_s', 'llm_calls', 'input_tokens', 'output_tokens', 'total_tokens',
    'tokens_incomplete', 'error', 'profile', 'model',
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

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, **kwargs: Any) -> None:
        with self._count_lock:
            self.calls += 1

    def on_llm_start(self, serialized: dict, prompts: list, *, run_id: UUID, **kwargs: Any) -> None:
        with self._count_lock:
            self.calls += 1

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        super().on_llm_end(response, **kwargs)
        generation = response.generations[0][0] if response.generations and response.generations[0] else None
        usage = getattr(generation.message, 'usage_metadata', None) if isinstance(generation, ChatGeneration) else None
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


def done_ids(path: Path) -> set[int]:
    """Ids ya guardados en el CSV de salida (para `--resume`)."""
    if not path.exists():
        return set()
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise SystemExit(f'{path} has other columns than this script; use a new --output')
        return {int(row['id']) for row in reader}


def git_commit() -> str:
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
        return f'{sha}-dirty' if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


# =============================================================================
def error_text(state: dict) -> str:
    """Errores de la ejecución como texto fijo: `nodo: causa; ...` (sin mensajes internos)."""
    from financial_analyst_agent.agent.run import NEEDS_APPROVAL, RECURSION_MESSAGE, UNEXPECTED_MESSAGE

    items = [f"{e['node']}: {e['cause']}" for e in state.get('error') or []]
    if state.get('status') == NEEDS_APPROVAL:
        items.append('run: stopped waiting for approval')
    if state.get('answer') == RECURSION_MESSAGE:
        items.append('run: step limit reached')
    if state.get('answer') == UNEXPECTED_MESSAGE:
        items.append('run: unexpected error')
    return '; '.join(items)


def sources_json(state: dict) -> str:
    return json.dumps([{'company': s.get('company'), 'fiscal_year': s.get('fiscal_year'),
                        'section': s.get('section')} for s in state.get('sources') or []],
                      ensure_ascii=False)


def contexts_json(state: dict) -> str:
    return json.dumps([s.get('text') for s in state.get('sources') or []], ensure_ascii=False)


def run_question(row: dict, run_agent, recursion_limit: int) -> dict:
    """Ejecuta una pregunta y devuelve su fila; nunca lanza una excepción."""
    state: dict = {}
    error = ''
    with counting() as counter:
        start = time.perf_counter()
        try:
            state = run_agent(row['question'], recursion_limit=recursion_limit, require_sql_approval=False)
            error = error_text(state)
        except Exception as exc:  # run_agent no debería lanzar, pero la corrida sigue igual
            logger.exception('Question %s failed', row['id'])
            error = f'exception: {type(exc).__name__}'
        elapsed = time.perf_counter() - start

    return {
        'id': row['id'], 'type': row['type'], 'question': row['question'],
        'expected_route': row.get('expected_route') or '',
        'route': state.get('route') or '', 'answer': state.get('answer') or '',
        'sql': state.get('sql') or '', 'sources': sources_json(state), 'contexts_json': contexts_json(state),
        'time_s': round(elapsed, 3), 'llm_calls': counter.calls,
        'input_tokens': counter.input_tokens, 'output_tokens': counter.output_tokens,
        'total_tokens': counter.total_tokens, 'tokens_incomplete': counter.incomplete,
        'error': error,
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


# =============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--profile', required=True, help='perfil de config/models.yaml (local o api)')
    parser.add_argument('--output', required=True, type=Path, help='CSV de salida')
    parser.add_argument('--ids', help='ids a ejecutar, p. ej. 1,14,26-28 (por defecto 1-40)')
    parser.add_argument('--resume', action='store_true', help='salta los ids que ya están en --output')
    parser.add_argument('--trace', action='store_true', help='envía trazas a Langfuse (apagado por defecto)')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')

    # Antes de importar el agente: `load_dotenv` no sobrescribe variables ya puestas.
    os.environ['LLM_PROFILE'] = args.profile
    if not args.trace:
        os.environ['LANGFUSE_TRACING_ENABLED'] = 'false'

    from financial_analyst_agent import observability
    from financial_analyst_agent.agent.limits import RECURSION_LIMIT
    from financial_analyst_agent.agent.run import run_agent
    from financial_analyst_agent.llm import profile_settings

    settings = profile_settings(args.profile)
    output: Path = args.output
    meta_path = output.with_name(output.name + '.meta.json')
    if output.exists() and not args.resume:
        raise SystemExit(f'{output} already exists; use --resume or another --output')
    output.parent.mkdir(parents=True, exist_ok=True)

    questions = load_questions(parse_ids(args.ids))
    skip = done_ids(output) if args.resume else set()
    pending = [q for q in questions if int(q['id']) not in skip]

    meta = {
        'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'commit': git_commit(),
        'profile': args.profile, 'provider': settings['provider'], 'model': settings['model'],
        'temperature': settings['temperature'], 'recursion_limit': RECURSION_LIMIT,
        'require_sql_approval': False, 'trace': args.trace,
        'questions_csv': str(QUESTIONS_CSV.relative_to(ROOT)),
        'n_questions': len(questions), 'ids': [int(q['id']) for q in questions],
        'resumed_skipped_ids': sorted(skip), 'warmup_question': WARMUP_QUESTION,
        'trace_ids': {},
    }
    write_meta(meta_path, meta)

    print(f'profile={args.profile} model={settings["model"]} questions={len(pending)} '
          f'(skipped {len(skip)}) output={output}')
    print('Warm-up (not saved)...', flush=True)
    warm = time.perf_counter()
    run_agent(WARMUP_QUESTION, recursion_limit=RECURSION_LIMIT, require_sql_approval=False)
    print(f'  warm-up took {time.perf_counter() - warm:.1f} s')

    for n, question in enumerate(pending, 1):
        row = run_question(question, run_agent, RECURSION_LIMIT)
        row.update(profile=args.profile, model=settings['model'])
        append_row(output, row)
        if args.trace:
            meta['trace_ids'][row['id']] = observability.last_trace_id()
            write_meta(meta_path, meta)
        print(f"[{n}/{len(pending)}] id={row['id']} route={row['route'] or '-'} "
              f"time={row['time_s']:.1f}s calls={row['llm_calls']} tokens={row['total_tokens']}"
              f"{' (incomplete)' if row['tokens_incomplete'] else ''} error={row['error'] or '-'}",
              flush=True)

    meta['finished_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    meta['n_executed'] = len(pending)
    write_meta(meta_path, meta)
    observability.flush()


# =============================================================================
if __name__ == '__main__':
    main(sys.argv[1:])
