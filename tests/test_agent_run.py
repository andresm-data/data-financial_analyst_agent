"""Pruebas de `run_agent`: límite de pasos y un solo reintento (todo con mocks).

Usan el grafo real (`build_graph`) y cambian solo lo que los nodos llaman por
dentro: el clasificador, el retriever, la herramienta SQL y el modelo.
"""
import chromadb.errors
import duckdb
import httpx
import ollama
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from financial_analyst_agent.agent import answer as answer_module
from financial_analyst_agent.agent import classifier, limits, run, tools
from financial_analyst_agent.agent.schemas import RouteDecision
from financial_analyst_agent.sql.validator import UnsafeSQLError

DOC = Document(page_content='Storms could disrupt our operations.', metadata={
    'company': 'Citigroup', 'fiscal_year': 2024, 'section': 'risk_factors',
    'section_title': 'Risk Factors', 'source_file': 'f.htm'})
SQL_OK = {'sql': 'SELECT 1', 'columns': ['x'], 'rows': [{'x': 1.5}], 'error': None, 'attempts': 1}


class Flaky:
    """Función que lanza `exc` las primeras `failures` veces y luego devuelve `result`."""

    def __init__(self, result=None, exc=None, failures=0):
        self.result, self.exc, self.failures, self.calls = result, exc, failures, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return self.result


ALWAYS = 10**6


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    """Sin la espera entre reintentos."""
    monkeypatch.setattr('langgraph.pregel._retry.time.sleep', lambda seconds: None)


@pytest.fixture
def mocks(monkeypatch):
    """Instala los mocks; cada prueba cambia solo el que le interesa."""
    def install(route='text', classify=None, retrieve=None, sql=None, llm=None) -> dict[str, Flaky]:
        fakes = {
            'classify': classify or Flaky(RouteDecision(route=route, reason='secret reason')),
            'retrieve': retrieve or Flaky([DOC]),
            'sql': sql or Flaky(SQL_OK),
            'llm': llm or Flaky(AIMessage('Storms could disrupt operations.')),
        }
        monkeypatch.setattr(classifier, 'get_classifier', lambda: RunnableLambda(lambda m: fakes['classify']()))
        monkeypatch.setattr(tools, 'text_retriever', lambda: RunnableLambda(lambda q: fakes['retrieve']()))
        monkeypatch.setattr(tools, 'answer_with_sql', fakes['sql'])
        monkeypatch.setattr(answer_module, 'answer_llm', lambda: RunnableLambda(lambda m: fakes['llm']()))
        return fakes
    return install


# =============================================================================
def test_recursion_limit_is_10_and_reaches_the_graph(monkeypatch):
    seen = {}

    class FakeGraph:
        def invoke(self, state, config):
            seen.update(config)
            return {**state, 'answer': 'ok'}

    monkeypatch.setattr(run, 'build_graph', lambda: FakeGraph())
    assert run.run_agent('q')['answer'] == 'ok'
    assert seen['recursion_limit'] == limits.RECURSION_LIMIT == 10


def test_low_recursion_limit_on_the_real_graph_returns_clear_message(mocks):
    mocks('both')
    assert run.run_agent('q', recursion_limit=2)['answer'] == run.RECURSION_MESSAGE


def test_longest_route_fits_in_the_limit(mocks):
    mocks('both')
    assert run.run_agent('q')['answer'].startswith('Storms')


def test_unexpected_error_does_not_escape(monkeypatch):
    def boom():
        raise RuntimeError('/secret/path')

    monkeypatch.setattr(run, 'build_graph', boom)
    assert run.run_agent('q')['answer'] == run.UNEXPECTED_MESSAGE


# =============================================================================
@pytest.mark.parametrize('route, name, exc', [
    ('text', 'retrieve', chromadb.errors.InternalError('db locked')),
    ('numbers', 'sql', ConnectionError('ollama down')),
    ('numbers', 'sql', duckdb.IOException('lock')),
])
def test_tool_that_fails_once_succeeds_after_one_retry(mocks, route, name, exc):
    result = [DOC] if name == 'retrieve' else SQL_OK
    tool = Flaky(result, exc, failures=1)
    mocks(route, **{name: tool})
    state = run.run_agent('q')
    assert tool.calls == 2
    assert not state.get('error') and state['answer'].startswith('Storms')


@pytest.mark.parametrize('route, name', [('text', 'retrieve'), ('numbers', 'sql')])
def test_tool_that_always_fails_stops_after_two_calls(mocks, route, name):
    tool = Flaky(exc=ConnectionError('down'), failures=ALWAYS)
    fakes = mocks(route, **{name: tool})
    state = run.run_agent('q')
    assert tool.calls == limits.MAX_ATTEMPTS == 2
    assert state['error'] and fakes['llm'].calls == 0


@pytest.mark.parametrize('exc', [
    TypeError('bug'), KeyError('bug'), UnsafeSQLError('DROP'), FileNotFoundError('finance.duckdb'),
    duckdb.BinderException('no column'),
])
def test_other_errors_are_not_retried(mocks, exc):
    tool = Flaky(exc=exc, failures=ALWAYS)
    mocks('numbers', sql=tool)
    assert run.run_agent('q')['error']
    assert tool.calls == 1


def test_sql_errors_returned_by_the_tool_are_not_retried(mocks):
    tool = Flaky({**SQL_OK, 'rows': [], 'error': 'La consulta falló tras 3 intentos.', 'attempts': 3})
    mocks('numbers', sql=tool)
    assert run.run_agent('q')['error']
    assert tool.calls == 1


@pytest.mark.parametrize('exc, expected', [
    (httpx.ConnectError('x'), True), (httpx.ReadTimeout('x'), True), (TimeoutError(), True),
    (ollama.ResponseError('crash', 500), True), (ollama.ResponseError('no model', 404), False),
    (httpx.UnsupportedProtocol('x'), False), (ValueError('x'), False),
    (chromadb.errors.InvalidArgumentError('x'), False), (duckdb.ParserException('x'), False),
])
def test_is_transient_uses_the_explicit_list(exc, expected):
    assert limits.is_transient(exc) is expected


def test_max_model_calls_per_question(mocks, monkeypatch):
    """Peor caso: cada nodo falla en su última llamada posible y se repite."""
    calls = {'sql': 0}

    def sql_tool(question):  # 3 llamadas al modelo; la última falla la primera vez
        calls['sql'] += 3
        if calls['sql'] == 3:
            raise ConnectionError('down')
        return SQL_OK

    decision = RouteDecision(route='both', reason='r')
    fakes = mocks(classify=Flaky(decision, ConnectionError('x'), 1),
                  llm=Flaky(AIMessage('ok'), ConnectionError('x'), 1))
    monkeypatch.setattr(tools, 'answer_with_sql', sql_tool)
    assert run.run_agent('q')['answer'].startswith('ok')
    assert (fakes['classify'].calls, calls['sql'], fakes['llm'].calls) == (2, 6, 2)
