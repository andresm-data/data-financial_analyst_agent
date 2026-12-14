"""Prueba un perfil de modelo (config/models.yaml) con 3 preguntas inventadas.

El perfil se elige con LLM_PROFILE; cada perfil se ejecuta en su propio proceso:

    LLM_PROFILE=local poetry run python scripts/try_model_profiles.py
    LLM_PROFILE=local_phi poetry run python scripts/try_model_profiles.py
    LLM_PROFILE=api poetry run python scripts/try_model_profiles.py   # requiere OPENAI_API_KEY

Primero ejecuta el agente completo (`run_agent`, sin aprobación humana) y luego
cada componente por separado: enrutamiento (`classify_question`), RAG (cadena
con cita) y SQL (generación, validación y ejecución, solo lectura).

Las preguntas NO vienen de `eval/questions.csv` ni se añaden ahí; el script
comprueba que no se parecen a ninguna. Tres preguntas no bastan para decir qué
perfil es mejor: la comparación completa es el 8 Dic con las 40 preguntas.
"""

import argparse
import csv
import difflib
import json
import logging
import re
import sys
import time
from pathlib import Path

from financial_analyst_agent.llm import LLMConfigError, get_llm, profile_settings

QUESTIONS_CSV = Path(__file__).resolve().parents[1] / 'eval' / 'questions.csv'
MAX_SIMILARITY = 0.8

# (ruta esperada, pregunta). Bancos y años con 10-K (2023-2025) y cifras.
CASES = [
    (
        'text',
        'What does Truist say about cybersecurity threats from third-party providers in its 2024 10-K?',
    ),
    (
        'numbers',
        "Give me the stockholders' equity of Goldman Sachs for 2019, in billions of dollars.",
    ),
    (
        'both',
        'How much revenue did Citigroup report for fiscal year 2025, '
        'and what does its 2025 10-K say explains the change?',
    ),
]


def normalize(text: str) -> str:
    return re.sub(r'[^a-z0-9 ]', '', ' '.join(text.lower().split()))


def check_questions_are_new(cases=CASES, path: Path = QUESTIONS_CSV) -> None:
    """Falla si una pregunta coincide o se parece (> 0.8) a una de eval/questions.csv."""
    with path.open(encoding='utf-8') as f:
        known = [normalize(row['question']) for row in csv.DictReader(f)]
    for _, question in cases:
        q = normalize(question)
        best = max(difflib.SequenceMatcher(None, q, k).ratio() for k in known)
        if q in known or best > MAX_SIMILARITY:
            sys.exit(f'Question too close to eval/questions.csv ({best:.2f}): {question}')


# =============================================================================
def run_case(expected: str, question: str) -> dict:
    from financial_analyst_agent.agent.run import run_agent

    start = time.perf_counter()
    state = run_agent(question, require_sql_approval=False)
    seconds = time.perf_counter() - start
    sources = [
        f'{s["company"]} | FY{s["fiscal_year"]} | {s["section"]}'
        for s in state.get('sources') or []
    ]

    print(f'\n=== [{expected}] {question}')
    print(
        f'Route: {state.get("route")} (expected {expected}: {"OK" if state.get("route") == expected else "WRONG"})'
    )
    print('Sources:' if sources else 'Sources: none')
    print(''.join(f'  - {s}\n' for s in dict.fromkeys(sources)), end='')
    print(f'SQL: {state.get("sql")}')
    print(f'Rows: {json.dumps(state.get("rows"), default=str)}')
    print(f'Error: {state.get("error")}')
    print(f'Answer: {state.get("answer")}')
    print(f'Time: {seconds:.1f} s')
    return {
        'expected': expected,
        'question': question,
        'route': state.get('route'),
        'sources': sources,
        'sql': state.get('sql'),
        'rows': state.get('rows'),
        'answer': state.get('answer'),
        'error': state.get('error'),
        'seconds': round(seconds, 1),
    }


def check_components() -> dict:
    """Cada componente por separado, con OK o FAIL y el motivo."""
    from financial_analyst_agent.agent.classifier import classify_question
    from financial_analyst_agent.rag.chain import get_chain, is_no_answer
    from financial_analyst_agent.sql.tool import answer_with_sql

    status = {}
    try:
        routes = [classify_question(q).route for _, q in CASES]
        ok = routes == [expected for expected, _ in CASES]
        status['classify'] = ('OK' if ok else 'FAIL', f'routes={routes}')
    except Exception as exc:
        status['classify'] = ('FAIL', f'{type(exc).__name__}: {exc}')

    try:
        result = get_chain(grounded=True).invoke(CASES[0][1])
        cited = [
            f'{d.metadata["company"]} | FY{d.metadata["fiscal_year"]}'
            for d in result.get('sources', [])
        ]
        ok = bool(result['context']) and not is_no_answer(result['answer']) and bool(cited)
        status['rag'] = (
            'OK' if ok else 'FAIL',
            f'{len(result["context"])} chunks, cited={cited}, answer={result["answer"][:120]!r}',
        )
    except Exception as exc:
        status['rag'] = ('FAIL', f'{type(exc).__name__}: {exc}')

    try:
        result = answer_with_sql(CASES[1][1])
        ok = result['error'] is None and bool(result['rows'])
        status['sql'] = (
            'OK' if ok else 'FAIL',
            f'sql={" ".join(result["sql"].split())!r}, rows={result["rows"]}, error={result["error"]}',
        )
    except Exception as exc:
        status['sql'] = ('FAIL', f'{type(exc).__name__}: {exc}')

    print('\n| Component | Status | Detail |\n|---|---|---|')
    for name, (state, detail) in status.items():
        print(f'| {name} | {state} | {detail} |')
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        '--agent-only', action='store_true', help='no probar los componentes por separado'
    )
    parser.add_argument('--out', type=Path, help='guardar los resultados en este JSON')
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    logging.getLogger('financial_analyst_agent.llm').setLevel(logging.INFO)
    check_questions_are_new()

    try:
        settings = profile_settings()
        get_llm()  # falla aquí, con un mensaje claro, si el perfil no existe o falta la clave
    except LLMConfigError as exc:
        sys.exit(f'Configuration error: {exc}')
    print(
        f'Profile: {settings["name"]} ({settings["provider"]}, {settings["model"]}, '
        f'temperature {settings["temperature"]})'
    )

    results = {
        'profile': settings['name'],
        'model': settings['model'],
        'cases': [run_case(expected, q) for expected, q in CASES],
    }
    if not args.agent_only:
        results['components'] = check_components()
    if args.out:
        args.out.write_text(
            json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding='utf-8'
        )


if __name__ == '__main__':
    main()
