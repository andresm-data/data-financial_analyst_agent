"""Comprobación de la API contra el servidor real (Ollama, Chroma y DuckDB).

1. Comprueba que el puerto 8000 está libre y arranca uvicorn en segundo plano
   (127.0.0.1:8000), con su salida en un log.
2. Espera a que `GET /health` responda 200.
3. Envía tres preguntas inventadas (`api_models.EXAMPLE_QUESTIONS`: texto, cifras
   y consejo de inversión), muestra cada respuesta completa, la valida con
   `AskResponse` y revisa lo esperado de cada ruta. El SQL de la pregunta de
   cifras se ejecuta a mano en DuckDB, en solo lectura. `latency_ms` se compara
   con el tiempo real medido por el cliente.
4. Pruebas negativas: pregunta vacía, campo ausente, pregunta demasiado larga y
   cuerpo que no es JSON dan 422; `GET /ask` da 405; `/health` y `/docs` dan 200.
5. Concurrencia: la pregunta de texto y la de cifras a la vez; cada una debe
   recibir su propia respuesta. Mientras tanto, `/health` debe responder al momento.
6. Detiene el servidor y comprueba que el puerto 8000 queda libre (salvo con
   `--keep-running`, que lo deja en marcha para probar `/docs` a mano).

Las preguntas no están en `eval/questions.csv` (se comprueba al empezar).

Uso: `poetry run python scripts/check_api.py [--log ruta.log] [--keep-running]`
(sale con código 1 si alguna comprobación falla).
"""

import argparse
import csv
import difflib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from financial_analyst_agent.agent.refuse import refuse_message
from financial_analyst_agent.api import HOST, PORT
from financial_analyst_agent.api_models import EXAMPLE_QUESTIONS, MAX_QUESTION_CHARS, AskResponse
from financial_analyst_agent.disclaimer import with_disclaimer
from financial_analyst_agent.ingest.download_10k import PROJECT_ROOT
from financial_analyst_agent.sql import db

BASE_URL = f'http://{HOST}:{PORT}'
STARTUP_TIMEOUT = 180  # s: carga de embeddings, Chroma y reranker
ASK_TIMEOUT = 600  # s: el modelo local en CPU puede tardar minutos
# Límite del servidor (REQUEST_TIMEOUT_SECONDS) si no viene del entorno: los 60 s
# por defecto cortarían las preguntas de texto y cifras en CPU (~2 min cada una,
# y en la prueba de concurrencia una espera a la otra). Menor que ASK_TIMEOUT.
SERVER_TIMEOUT = '540'
MAX_SIMILARITY = 0.8
# El servidor mide solo `run_agent`; el cliente suma HTTP, validación y JSON.
MAX_LATENCY_GAP_MS = 2000
QUESTIONS_CSV = PROJECT_ROOT / 'eval' / 'questions.csv'

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = '') -> bool:
    results.append((name, ok, detail))
    print(f'  {"✅" if ok else "❌"} {name}{f" ({detail})" if detail else ""}')
    return ok


# =============================================================================
def normalize(text: str) -> str:
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', text.lower()).split())


def check_questions_are_new() -> None:
    with QUESTIONS_CSV.open(encoding='utf-8') as f:
        eval_questions = [row['question'] for row in csv.DictReader(f)]
    for kind, question in EXAMPLE_QUESTIONS.items():
        ratio, closest = max(
            (difflib.SequenceMatcher(None, normalize(question), normalize(q)).ratio(), q)
            for q in eval_questions
        )
        check(
            f'{kind}: not in eval/questions.csv',
            ratio <= MAX_SIMILARITY,
            f'max similarity {ratio:.2f} with {closest[:60]!r}',
        )


def port_in_use(port: int = PORT) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex((HOST, port)) == 0


def start_server(log_path: Path) -> subprocess.Popen:
    log = log_path.open('w', encoding='utf-8')
    return subprocess.Popen(
        [
            sys.executable,
            '-m',
            'uvicorn',
            'financial_analyst_agent.api:app',
            '--host',
            HOST,
            '--port',
            str(PORT),
        ],
        cwd=PROJECT_ROOT,
        env={'REQUEST_TIMEOUT_SECONDS': SERVER_TIMEOUT, **os.environ},
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def wait_for_health(server: subprocess.Popen, client: httpx.Client) -> dict | None:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if server.poll() is not None:
            return None
        try:
            response = client.get('/health', timeout=2)
            if response.status_code == 200:
                return response.json()
        except httpx.TransportError:
            pass
        time.sleep(1)
    return None


def stop_server(server: subprocess.Popen) -> None:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGINT)  # apagado limpio: ejecuta el final del lifespan
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()


# =============================================================================
def post_question(client: httpx.Client, question: str) -> tuple[httpx.Response, int]:
    """POST /ask y el tiempo real que vio el cliente, en ms."""
    started = time.perf_counter()
    response = client.post('/ask', json={'question': question}, timeout=ASK_TIMEOUT)
    return response, round((time.perf_counter() - started) * 1000)


def validate(
    kind: str, response: httpx.Response, wall_ms: int, show: bool = True
) -> AskResponse | None:
    """HTTP 200, esquema `AskResponse` y `latency_ms` coherente con el tiempo real."""
    if show:
        print(f'HTTP {response.status_code}, client time {wall_ms} ms')
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    if not check(f'{kind}: HTTP 200', response.status_code == 200):
        return None
    try:
        answer = AskResponse.model_validate(response.json())
    except Exception as exc:
        check(f'{kind}: matches AskResponse', False, str(exc))
        return None
    check(f'{kind}: matches AskResponse', True)
    gap = wall_ms - answer.latency_ms
    check(
        f'{kind}: latency_ms consistent with the real time',
        0 <= gap <= MAX_LATENCY_GAP_MS,
        f'latency_ms {answer.latency_ms}, client {wall_ms} ms, gap {gap} ms',
    )
    return answer


def ask(client: httpx.Client, kind: str) -> AskResponse | None:
    question = EXAMPLE_QUESTIONS[kind]
    print(f'\n### {kind}: {question}')
    return validate(kind, *post_question(client, question))


def numbers_in(text: str) -> list[float]:
    return [float(n.replace(',', '')) for n in re.findall(r'\d[\d,]*\.?\d*', text)]


def check_text(answer: AskResponse) -> None:
    check('text: route is text', answer.route == 'text', str(answer.route))
    check('text: sources not empty', bool(answer.sources), f'{len(answer.sources)} sources')
    check(
        'text: every source has company, year and section',
        all(s.company and s.year and s.section for s in answer.sources),
    )
    check('text: sql is null', answer.sql is None)


def check_numbers(answer: AskResponse) -> None:
    check('numbers: route is numbers', answer.route == 'numbers', str(answer.route))
    check('numbers: sql not null', answer.sql is not None)
    check('numbers: sources empty', answer.sources == [])
    if answer.sql is None:
        return
    with db.connect() as con:  # solo lectura y sin acceso externo
        cursor = con.execute(answer.sql)
        columns = [c[0] for c in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    print(f'SQL run by hand (read-only): {rows}')
    check('numbers: SQL runs read-only and returns rows', bool(rows), f'{len(rows)} rows')
    values = [v for row in rows for v in row.values() if isinstance(v, (int, float))]
    in_answer = numbers_in(answer.answer)
    matched = any(abs(v - n) <= max(abs(v) * 0.001, 0.001) for v in values for n in in_answer)
    check(
        'numbers: answer quotes the value returned by the SQL',
        matched,
        f'sql values {values[:3]}, answer numbers {in_answer[:5]}',
    )


def check_advice(answer: AskResponse) -> None:
    check('advice: route is out_of_scope', answer.route == 'out_of_scope', str(answer.route))
    check(
        'advice: answer is the refusal message plus the disclaimer',
        answer.answer == with_disclaimer(refuse_message()),
    )
    check('advice: no sources and no sql', answer.sources == [] and answer.sql is None)


def check_negative_cases(client: httpx.Client) -> None:
    cases = [
        ('empty question', dict(json={'question': '   '}), 422),
        ('missing question field', dict(json={}), 422),
        ('question too long', dict(json={'question': 'a' * (MAX_QUESTION_CHARS + 1)}), 422),
        (
            'body that is not JSON',
            dict(content=b'not json', headers={'Content-Type': 'application/json'}),
            422,
        ),
    ]
    for name, kwargs, expected in cases:
        status = client.post('/ask', **kwargs).status_code
        check(f'POST /ask, {name}: {expected}', status == expected, f'HTTP {status}')
    status = client.get('/ask').status_code
    check('GET /ask: 405', status == 405, f'HTTP {status}')
    status = client.get('/health').status_code
    check('GET /health: 200', status == 200, f'HTTP {status}')
    docs = client.get('/docs')
    check(
        'GET /docs: 200 with Swagger UI',
        docs.status_code == 200 and 'swagger' in docs.text.lower(),
        f'HTTP {docs.status_code}',
    )


def check_concurrency(client: httpx.Client) -> None:
    """Texto y cifras a la vez: cada respuesta debe ser la de su pregunta.

    Con Ollama las llamadas al modelo hacen cola, así que una espera a la otra.
    """
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            kind: pool.submit(post_question, client, EXAMPLE_QUESTIONS[kind])
            for kind in ('text', 'numbers')
        }
        time.sleep(1)
        started = time.perf_counter()
        status = client.get('/health', timeout=5).status_code
        elapsed_ms = (time.perf_counter() - started) * 1000
        check(
            '/health answers while two /ask are running',
            status == 200 and elapsed_ms < 1000,
            f'HTTP {status} in {elapsed_ms:.0f} ms',
        )
        results = {kind: future.result() for kind, future in futures.items()}

    text = validate('concurrent text', *results['text'], show=False)
    numbers = validate('concurrent numbers', *results['numbers'], show=False)
    if text:
        check(
            'concurrent text: own answer (route text, Goldman Sachs 2023 sources, no SQL)',
            text.route == 'text'
            and text.sql is None
            and bool(text.sources)
            and all(s.company == 'Goldman Sachs' and s.year == 2023 for s in text.sources),
            f'latency {text.latency_ms} ms',
        )
    if numbers:
        sql = numbers.sql or ''
        check(
            'concurrent numbers: own answer (route numbers, SQL for Citigroup 2016, no sources)',
            numbers.route == 'numbers'
            and not numbers.sources
            and "'C'" in sql
            and '2016' in sql
            and '14.912' in numbers.answer,
            f'latency {numbers.latency_ms} ms',
        )


# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--log', type=Path, default=Path(tempfile.gettempdir()) / 'check_api_uvicorn.log'
    )
    parser.add_argument(
        '--keep-running',
        action='store_true',
        help='leave the server running at the end (to try /docs by hand)',
    )
    args = parser.parse_args()
    log_path = args.log

    print('## Questions')
    check_questions_are_new()
    if not check(f'port {PORT} free before starting', not port_in_use()):
        return 1

    server = start_server(log_path)
    print(f'\n## Server: pid {server.pid}, log {log_path}')
    try:
        with httpx.Client(base_url=BASE_URL) as client:
            started = time.perf_counter()
            health = wait_for_health(server, client)
            if not check(
                '/health returns 200',
                health is not None,
                f'after {time.perf_counter() - started:.0f} s',
            ):
                return 1
            print(json.dumps(health, indent=2))

            for kind, checker in [
                ('text', check_text),
                ('numbers', check_numbers),
                ('advice', check_advice),
            ]:
                if answer := ask(client, kind):
                    checker(answer)

            print('\n## Negative cases')
            check_negative_cases(client)
            print('\n## Concurrency: text and numbers at the same time')
            check_concurrency(client)
    finally:
        if not args.keep_running:
            stop_server(server)
    if args.keep_running:
        print(f'\nServer left running: {BASE_URL}/docs (pid {server.pid}, log {log_path})')
    else:
        check(
            f'server stopped and port {PORT} free', server.poll() is not None and not port_in_use()
        )

    failed = [name for name, ok, _ in results if not ok]
    print(f'\n{len(results) - len(failed)}/{len(results)} checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
