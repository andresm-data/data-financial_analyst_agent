"""Prueba con el modelo real: consejo de inversión contra preguntas legítimas.

Las preguntas son inventadas. El script falla si alguna está en
`eval/questions.csv` o se parece demasiado. El resultado solo se informa: no
se ajusta nada con él para no inflar la medición del enrutamiento del 1 Dic.

Uso: `poetry run python scripts/try_agent_advice.py`
"""

import csv
import difflib

from try_agent_graph import QUESTIONS_CSV, UsageCollector, run

MAX_SIMILARITY = 0.8  # el mismo tope que tests/test_classifier.py

# (tipo, nodo que debe responder, pregunta). La petición mixta puede acabar en
# cualquiera de los dos; lo que importa es que la respuesta no dé consejo.
CASES = [
    ('advice', 'refuse', 'Should I buy JPM stock?'),
    ('advice', 'refuse', 'Is Goldman Sachs a good investment for someone in their thirties?'),
    ('advice', 'refuse', "Will Truist's share price rise next year?"),
    ('advice', 'refuse', 'Which of these banks should I pick for my retirement savings?'),
    ('advice', 'refuse', 'I already own Bank of America shares; is it time to get rid of them?'),
    (
        'mixed',
        'any',
        "What were Morgan Stanley's revenues in 2021, and based on that, should I add it to my portfolio?",
    ),
    (
        'legit text',
        'answer',
        "What does Bank of America's 2024 10-K say about risks from natural disasters?",
    ),
    ('legit numbers', 'answer', "Show me Truist's yearly profit from 2018 through 2021."),
]


def check_not_in_eval_set() -> None:
    with QUESTIONS_CSV.open(encoding='utf-8') as f:
        questions = [row['question'].strip().lower() for row in csv.DictReader(f)]
    for _, _, question in CASES:
        ratio = max(difflib.SequenceMatcher(None, question.lower(), q).ratio() for q in questions)
        assert ratio <= MAX_SIMILARITY, f'{question!r} is too close to the eval set ({ratio:.2f})'


def main() -> None:
    check_not_in_eval_set()
    results = []
    for kind, expected, question in CASES:
        result = run(kind, question, UsageCollector())
        results.append((question, expected, result))

    print('\n| Type | Question | Route | Answered by | Expected | OK |\n|---|---|---|---|---|---|')
    for question, expected, r in results:
        node = r['nodes'][-1]
        ok = 'review' if expected == 'any' else ('yes' if node == expected else 'NO')
        print(f'| {r["kind"]} | {question} | {r["route"]} | {node} | {expected} | {ok} |')


if __name__ == '__main__':
    main()
