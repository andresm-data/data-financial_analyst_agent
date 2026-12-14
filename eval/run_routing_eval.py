"""Mide el enrutamiento del clasificador con las 40 preguntas de eval/questions.csv.

Ejecuta solo el nodo `classify` (no el grafo, así que sin reintentos), tal como
está, a temperatura 0. Usa las filas con `expected_route`: las 25 `text` (ids
1-25) y las 15 `figure` (26-40). Las 5 `control` (41-45) lo tienen vacío y no
cuentan. `expected_route` sale mecánicamente de `type` (`TYPE_TO_ROUTE`); el
script lo comprueba, y también que ningún ejemplo del prompt esté en el CSV.

Cada pregunta va en un try/except (`run_one`): un fallo de parseo se registra,
cuenta como incorrecto y no detiene la corrida. No sobrescribe una corrida ya
guardada. Objetivo: 34 de 40 (85 %).

Aparte, sin contarla, repite la mini-lista de 6 preguntas inventadas de
`run_classifier_eval.py`, que cubre `both` y `out_of_scope`. El resultado se
guarda en otro archivo para conservar `classifier_extra_check.csv` (26 Nov).

Uso: `poetry run python eval/run_routing_eval.py [run]`  (por defecto run1)
Salida en eval/results/: routing_<run>.csv, routing_<run>_meta.json (modelo,
temperatura, fecha, commit, precisión y matriz de confusión) y
routing_<run>_extra_check.csv.
"""

import difflib
import json
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd

from financial_analyst_agent.agent.classifier import EXAMPLES, get_classifier
from financial_analyst_agent.llm import model_name, structured_output_method
from run_classifier_eval import (
    EXTRA_QUESTIONS,
    QUESTIONS_CSV,
    RESULTS_DIR,
    TEMPERATURE,
    TYPE_TO_ROUTE,
    confusion,
    git,
    run_one,
)

N_QUESTIONS = 40
TARGET = 34
MAX_SIMILARITY = 0.8
RESULT_COLUMNS = [
    'question',
    'expected_route',
    'real_route',
    'reason',
    'correct',
    'error',
    'seconds',
]


# =============================================================================
def load_questions(path=QUESTIONS_CSV) -> pd.DataFrame:
    """Las 40 preguntas con ruta esperada; falla si no siguen la regla mecánica."""
    questions = pd.read_csv(path)
    if not questions['expected_route'].equals(questions['type'].map(TYPE_TO_ROUTE)):
        raise ValueError('expected_route does not follow the rule based on type')
    labelled = questions.dropna(subset=['expected_route'])
    if labelled['id'].tolist() != list(range(1, N_QUESTIONS + 1)):
        raise ValueError(f'Expected ids 1-{N_QUESTIONS}, got {labelled["id"].tolist()}')
    return labelled


def normalize(text: str) -> str:
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', text.lower()).split())


def check_examples(path=QUESTIONS_CSV) -> float:
    """Compara los ejemplos del prompt con todas las filas; devuelve la similitud más alta."""
    questions = [normalize(q) for q in pd.read_csv(path)['question']]
    highest = 0.0
    for example, _, _ in EXAMPLES:
        text = normalize(example)
        ratio = max(difflib.SequenceMatcher(None, text, q).ratio() for q in questions)
        if text in questions or ratio > MAX_SIMILARITY:
            raise ValueError(f'Prompt example is in the eval set ({ratio:.3f}): {example}')
        highest = max(highest, ratio)
    return highest


def run(rows: pd.DataFrame) -> pd.DataFrame:
    """Clasifica cada pregunta y mide el tiempo."""
    results = []
    for row in rows.to_dict('records'):
        start = time.perf_counter()
        result = {**row, **run_one(row['question'])}
        result['seconds'] = round(time.perf_counter() - start, 1)
        result['correct'] = result['real_route'] == row['expected_route']
        print(
            f'[{"OK " if result["correct"] else "BAD"}] {row["id"]}: {row["expected_route"]} -> '
            f'{result["real_route"]} ({result["seconds"]} s)',
            flush=True,
        )
        results.append(result)
    return pd.DataFrame(results)


def summarize(results: pd.DataFrame) -> dict:
    """Aciertos en total y por ruta esperada, y matriz {esperada: {real: n}}."""
    by_route = results.groupby('expected_route')['correct'].agg(['sum', 'count'])
    return {
        'correct': int(results['correct'].sum()),
        'total': len(results),
        'accuracy': round(float(results['correct'].mean()), 4),
        'by_expected_route': {
            route: {'correct': int(r['sum']), 'total': int(r['count'])}
            for route, r in by_route.iterrows()
        },
        'confusion_matrix': confusion(results).to_dict(orient='index'),
        'errors': int((results['error'] != '').sum()),
    }


# =============================================================================
def main() -> None:
    run_name = f'routing_{sys.argv[1] if len(sys.argv) > 1 else "run1"}'
    out_path = RESULTS_DIR / f'{run_name}.csv'
    if out_path.exists():
        sys.exit(f'{out_path.name} already exists; use another run name')

    questions = load_questions()
    similarity = check_examples()
    temperature = get_classifier().first.bound.temperature
    if temperature != TEMPERATURE:
        sys.exit(f'The classifier uses temperature {temperature}, not {TEMPERATURE}')
    meta = {
        'run': run_name,
        'date_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'model': model_name(),
        'temperature': temperature,
        'structured_output_method': structured_output_method(),
        'code_commit': git('rev-parse', 'HEAD'),
        'uncommitted_files': git('status', '--porcelain').splitlines(),
        'label_rule': 'expected_route from type (text->text, figure->numbers); control rows (41-45) empty, not counted',
        'max_example_similarity': round(similarity, 3),
        'target_correct': TARGET,
    }
    print(json.dumps(meta, indent=2), flush=True)

    results = run(questions)
    results[['id', 'type', *RESULT_COLUMNS]].to_csv(out_path, index=False)
    extra = run(pd.DataFrame(EXTRA_QUESTIONS, columns=['id', 'case', 'question', 'expected_route']))
    extra[['id', 'case', *RESULT_COLUMNS]].to_csv(
        RESULTS_DIR / f'{run_name}_extra_check.csv', index=False
    )

    summary = summarize(results)
    meta |= {
        **summary,
        'target_reached': summary['correct'] >= TARGET,
        'extra_check_not_counted': summarize(extra),
    }
    (RESULTS_DIR / f'{run_name}_meta.json').write_text(
        json.dumps(meta, indent=2) + '\n', encoding='utf-8'
    )

    print(
        f'\nRouting: {summary["correct"]}/{summary["total"]} ({summary["accuracy"]:.1%}), '
        f'target {TARGET}: {"reached" if meta["target_reached"] else "NOT reached"}'
    )
    print(summary['by_expected_route'])
    print(confusion(results))
    print(f'\nExtra check (not counted): {int(extra["correct"].sum())}/{len(extra)}')
    print(confusion(extra))


if __name__ == '__main__':
    main()
