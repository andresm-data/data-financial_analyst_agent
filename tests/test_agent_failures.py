"""Fallos simulados de punta a punta con `run_agent` sobre el grafo real (con mocks).

Cada caso imprime el estado final y la respuesta:
`poetry run pytest --no-cov -s tests/test_agent_failures.py`
"""
import functools
import json

import chromadb.errors
import duckdb
import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from financial_analyst_agent.agent import errors as e
from financial_analyst_agent.agent.run import run_agent
from financial_analyst_agent.sql import db
from financial_analyst_agent.sql.tool import answer_with_sql
from tests.conftest import ALWAYS, Flaky

SECRET = '/home/someone/data/private token=abc123'


def ask(title: str) -> dict:
    """Ejecuta el agente, imprime el resultado y comprueba que no hay detalles internos."""
    state = run_agent('How much did Citigroup earn in 2024, and what are its risks?')
    shown = {k: v for k, v in state.items() if k not in ('question', 'answer')}
    print(f'\n=== {title}\nState: {json.dumps(shown, default=str)}\nAnswer: {state["answer"]}')
    for text in (SECRET, '/home', 'Traceback', 'Exception', 'Error:', 'secret reason'):
        assert text not in state['answer']
    return state


def real_sql_tool(generated: Flaky, connect=db.connect):
    """La herramienta SQL real con un modelo falso (el mismo para generar y corregir)."""
    chain = RunnableLambda(lambda x: generated())
    return functools.partial(answer_with_sql, chain=chain, repair=chain, connect=connect)


# =============================================================================
def test_retrieve_text_fails_on_text_route(mocks, caplog):
    fakes = mocks('text', retrieve=Flaky(exc=chromadb.errors.InternalError(SECRET), failures=ALWAYS))
    state = ask('retrieve_text fails (text)')
    assert state['error'] == [e.failure('retrieve_text', e.INDEX_DOWN)]
    assert state['answer'] == e.failure_answer(state['error'])
    assert fakes['retrieve'].calls == 2 and fakes['llm'].calls == 0
    assert SECRET in caplog.text  # el detalle completo sí está en el log


def test_missing_database_on_numbers_route(mocks, tmp_path):
    generated = Flaky('SELECT value FROM financials')
    connect = functools.partial(db.connect, tmp_path / 'missing.duckdb')
    fakes = mocks('numbers', sql=real_sql_tool(generated, connect))
    state = ask('DuckDB file not found (numbers)')
    assert state['error'] == [e.failure('query_sql', e.DATABASE_DOWN)]
    assert state['answer'] == e.failure_answer(state['error'])
    assert generated.calls == 1 and fakes['llm'].calls == 0  # no es transitorio: sin reintento


def test_duckdb_connection_fails_on_numbers_route(mocks):
    """`run_sql` convierte el error de DuckDB en un error de SQL: la herramienta
    gasta sus 3 intentos y el grafo no añade ninguno más."""
    generated = Flaky('SELECT value FROM financials')
    connect = Flaky(exc=duckdb.IOException(f'IO Error: {SECRET}'), failures=ALWAYS)
    fakes = mocks('numbers', sql=real_sql_tool(generated, connect))
    state = ask('DuckDB connection fails (numbers)')
    assert state['error'] == [e.failure('query_sql', e.DATABASE_DOWN)]
    assert state['answer'] == e.failure_answer(state['error'])
    assert generated.calls == 3 and fakes['llm'].calls == 0


@pytest.mark.parametrize('exc', [ConnectionError(SECRET), httpx.ReadTimeout(SECRET)])
def test_ollama_down_during_classify_jumps_to_answer(mocks, exc):
    fakes = mocks(classify=Flaky(exc=exc, failures=ALWAYS))
    state = ask(f'Ollama down in classify ({type(exc).__name__})')
    assert 'route' not in state
    assert state['error'] == [e.failure('classify', e.MODEL_DOWN)]
    assert state['answer'] == e.failure_answer(state['error'])
    assert fakes['classify'].calls == 2
    assert fakes['retrieve'].calls == fakes['sql'].calls == fakes['llm'].calls == 0


def test_unparseable_classifier_output_is_not_retried(mocks):
    fakes = mocks(classify=Flaky(None))
    assert ask('Unparseable classifier output')['error'] == [e.failure('classify', e.UNCLEAR)]
    assert fakes['classify'].calls == 1


def test_sql_fails_but_text_works_on_both_route(mocks):
    mocks('both', sql=Flaky(exc=ConnectionError(SECRET), failures=ALWAYS))
    state = ask('query_sql fails, retrieve_text works (both)')
    assert state['error'] == [e.failure('query_sql', e.MODEL_DOWN)]
    assert state['answer'].startswith('Storms could disrupt operations.')
    assert 'Citigroup | FY2024 | Risk Factors' in state['answer']
    assert 'financials table' not in state['answer']
    assert state['answer'].endswith(e.incomplete_note(state['error']))


def test_invented_figure_is_dropped_when_sql_failed(mocks):
    mocks('both', sql=Flaky(exc=ConnectionError(), failures=ALWAYS),
          llm=Flaky(AIMessage('Citigroup earned USD 12.7 billion (financials table).')))
    answer = ask('query_sql fails and the model invents a figure (both)')['answer']
    assert '12.7' not in answer and 'financials table' not in answer
    assert answer.startswith('I do not know')


def test_text_fails_but_sql_works_on_both_route(mocks):
    mocks('both', retrieve=Flaky(exc=chromadb.errors.InternalError(), failures=ALWAYS),
          llm=Flaky(AIMessage('The value is 1.5 (financials table).')))
    state = ask('retrieve_text fails, query_sql works (both)')
    assert state['answer'].startswith('The value is 1.5')
    assert state['answer'].endswith(e.incomplete_note([e.failure('retrieve_text', e.INDEX_DOWN)]))


def test_both_tools_fail_and_both_errors_are_kept(mocks):
    down = {'exc': ConnectionError(SECRET), 'failures': ALWAYS}
    fakes = mocks('both', retrieve=Flaky(**down), sql=Flaky(**down))
    state = ask('both tools fail (both)')
    assert [f['node'] for f in state['error']] == ['retrieve_text', 'query_sql']
    assert state['answer'] == e.failure_answer(state['error'])
    assert fakes['llm'].calls == 0


def test_sql_tool_runs_out_of_internal_retries(mocks):
    generated = Flaky('SELECT missing_column FROM financials')
    connect = Flaky(exc=duckdb.BinderException(SECRET), failures=ALWAYS)
    mocks('numbers', sql=real_sql_tool(generated, connect))
    state = ask('SQL tool out of retries (numbers)')
    assert state['error'] == [e.failure('query_sql', e.SQL_FAILED)]
    assert state['answer'] == e.failure_answer(state['error'])
    assert generated.calls == 3


def test_unsafe_sql_is_not_retried(mocks):
    generated = Flaky('DROP TABLE financials')
    mocks('numbers', sql=real_sql_tool(generated))
    assert ask('unsafe SQL (numbers)')['error'] == [e.failure('query_sql', e.SQL_UNSAFE)]
    assert generated.calls == 1


def test_answer_model_fails_keeps_every_error(mocks):
    down = {'exc': ConnectionError(SECRET), 'failures': ALWAYS}
    fakes = mocks('both', sql=Flaky(**down), llm=Flaky(**down))
    state = ask('query_sql and the answer model fail (both)')
    assert [f['node'] for f in state['error']] == ['query_sql', 'answer']
    assert state['answer'] == e.failure_answer(state['error'])
    assert fakes['llm'].calls == 2
