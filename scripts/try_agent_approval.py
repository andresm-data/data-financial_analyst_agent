"""Prueba real (Ollama y DuckDB) de la aprobación humana, con una pregunta de cifras.

Pregunta dos veces lo mismo con la aprobación activada: una se aprueba ("yes")
y otra se rechaza ("no"). Cuenta las llamadas a la herramienta SQL para
demostrar cuándo se ejecuta. La pregunta es inventada: el script falla si se
parece demasiado a alguna de `eval/questions.csv`.

Uso: `poetry run python scripts/try_agent_approval.py`
"""

import csv
import difflib
import time

from financial_analyst_agent.agent import tools
from financial_analyst_agent.agent.run import NEEDS_APPROVAL, resume_agent, run_agent
from try_agent_graph import QUESTIONS_CSV

QUESTION = 'How much net income did Goldman Sachs report for 2019?'
MAX_SIMILARITY = 0.8


def main() -> None:
    with QUESTIONS_CSV.open(encoding='utf-8') as f:
        questions = [row['question'].lower() for row in csv.DictReader(f)]
    ratio = max(difflib.SequenceMatcher(None, QUESTION.lower(), q).ratio() for q in questions)
    assert ratio <= MAX_SIMILARITY, 'test question is too close to the eval set'
    print(f'Question: {QUESTION} (highest similarity with the eval set: {ratio:.3f})')

    real_tool, calls = tools.answer_with_sql, []

    def counting_tool(question):
        calls.append(question)
        return real_tool(question)

    tools.answer_with_sql = counting_tool
    for decision, expected in (('yes', 1), ('no', 0)):
        calls.clear()
        start = time.perf_counter()
        result = run_agent(QUESTION, require_sql_approval=True)
        assert result.get('status') == NEEDS_APPROVAL, result
        assert not calls
        print(
            f'\n=== Decision: {decision}\nPaused after {time.perf_counter() - start:.0f} s, '
            f'SQL calls: {len(calls)}\n{result["message"]}'
        )

        state = resume_agent(result['thread_id'], decision)
        print(
            f'--- resumed: SQL calls: {len(calls)}, total {time.perf_counter() - start:.0f} s\n'
            f'SQL: {state.get("sql")}\nRows: {state.get("rows")}\nAnswer: {state["answer"]}'
        )
        assert len(calls) == expected


if __name__ == '__main__':
    main()
