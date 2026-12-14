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
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from financial_analyst_agent.agent import answer as answer_module
from financial_analyst_agent.agent import errors as e
from financial_analyst_agent.agent import tools
from financial_analyst_agent.agent.run import run_agent
from financial_analyst_agent.rag.chain import get_retriever
from financial_analyst_agent.rag.vectorstore import get_vectorstore
from financial_analyst_agent.sql import db
from financial_analyst_agent.sql.tool import answer_with_sql
from tests.conftest import ALWAYS, Flaky

REAL_TEXT_RETRIEVER = tools.text_retriever  # la fixture `mocks` lo sustituye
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
    fakes = mocks(
        'text', retrieve=Flaky(exc=chromadb.errors.InternalError(SECRET), failures=ALWAYS)
    )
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
    mocks(
        'both',
        sql=Flaky(exc=ConnectionError(), failures=ALWAYS),
        llm=Flaky(AIMessage('Citigroup earned USD 12.7 billion (financials table).')),
    )
    answer = ask('query_sql fails and the model invents a figure (both)')['answer']
    assert '12.7' not in answer and 'financials table' not in answer
    assert answer.startswith('I do not know')


def test_text_fails_but_sql_works_on_both_route(mocks):
    mocks(
        'both',
        retrieve=Flaky(exc=chromadb.errors.InternalError(), failures=ALWAYS),
        llm=Flaky(AIMessage('The value is 1.5 (financials table).')),
    )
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


# =============================================================================
@pytest.fixture
def temp_index(mocks, monkeypatch, tmp_path):
    """`text_retriever` real sobre un índice temporal que aún no existe (sin reranker)."""

    def open_store():
        return get_vectorstore(tmp_path / 'missing_index', DeterministicFakeEmbedding(size=8))

    def install(route):
        fakes = mocks(route)
        monkeypatch.setattr(tools, 'text_retriever', REAL_TEXT_RETRIEVER)
        return fakes, open_store

    monkeypatch.setattr(tools, 'get_vectorstore', open_store)
    monkeypatch.setattr(tools, 'default_retriever', get_retriever)
    REAL_TEXT_RETRIEVER.cache_clear()
    yield install
    REAL_TEXT_RETRIEVER.cache_clear()


def add_chunk(store) -> None:
    metadata = {
        'company': 'Citigroup',
        'ticker': 'C',
        'fiscal_year': 2024,
        'section': 'risk_factors',
        'section_title': 'Risk Factors',
        'source_file': 'f.htm',
        'chunk_id': 'C_2024_rf_0000',
    }
    store.add_documents(
        [Document('Storms could disrupt our operations.', metadata=metadata)],
        ids=['C_2024_rf_0000'],
    )


def test_empty_index_is_reported_and_works_after_indexing(temp_index):
    fakes, open_store = temp_index('text')
    state = ask('empty index (text)')
    assert state['error'] == [e.failure('retrieve_text', e.INDEX_EMPTY)]
    assert state['answer'] == e.failure_answer(state['error'])
    assert fakes['llm'].calls == 0

    add_chunk(open_store())  # el error no quedó en la caché
    state = ask('same process, after indexing (text)')
    assert not state['error'] and state['answer'].startswith('Storms')


def test_empty_index_on_both_route_still_answers_with_sql(temp_index, monkeypatch):
    temp_index('both')
    reply = RunnableLambda(lambda m: AIMessage('The value is 1.5 (financials table).'))
    monkeypatch.setattr(answer_module, 'answer_llm', lambda: reply)
    state = ask('empty index, query_sql works (both)')
    assert state['answer'].startswith('The value is 1.5')
    assert state['answer'].endswith(e.incomplete_note([e.failure('retrieve_text', e.INDEX_EMPTY)]))


def test_year_that_is_not_indexed_is_not_an_error(temp_index):
    _, open_store = temp_index('text')
    add_chunk(open_store())
    state = run_agent('What are the risks of Citigroup in 2011?')
    assert not state['error'] and state['sources'] == []
    assert state['answer'] == answer_module.NO_CONTEXT


def test_empty_index_is_not_retried(temp_index, monkeypatch):
    _, open_store = temp_index('text')
    opened = []
    monkeypatch.setattr(tools, 'get_vectorstore', lambda: opened.append(1) or open_store())
    run_agent('q')
    assert len(opened) == 1
