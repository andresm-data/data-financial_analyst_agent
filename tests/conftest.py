"""Mocks compartidos por las pruebas del agente sobre el grafo real.

Se cambia solo lo que los nodos llaman por dentro (clasificador, retriever,
herramienta SQL y modelo): nunca se tocan Ollama, Chroma ni DuckDB.
"""
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from financial_analyst_agent.agent import answer, classifier, tools
from financial_analyst_agent.agent.schemas import RouteDecision

DOC = Document(page_content='Storms could disrupt our operations.', metadata={
    'company': 'Citigroup', 'fiscal_year': 2024, 'section': 'risk_factors',
    'section_title': 'Risk Factors', 'source_file': 'f.htm'})
SQL_OK = {'sql': 'SELECT 1', 'columns': ['x'], 'rows': [{'x': 1.5}], 'error': None, 'attempts': 1}
ALWAYS = 10**6


@pytest.fixture(autouse=True)
def no_langfuse(monkeypatch):
    """Las pruebas nunca envían trazas, aunque el `.env` tenga claves de Langfuse."""
    from financial_analyst_agent import observability
    monkeypatch.setenv(observability.ENABLED_VAR, 'false')
    observability.handler_factory.cache_clear()
    yield
    observability.handler_factory.cache_clear()


class Flaky:
    """Función que lanza `exc` las primeras `failures` veces y luego devuelve `result`."""

    def __init__(self, result=None, exc=None, failures=0):
        self.result, self.exc, self.failures, self.calls = result, exc, failures, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return self.result


@pytest.fixture
def mocks(monkeypatch):
    """Instala los mocks (y quita la espera entre reintentos); cada prueba cambia el suyo."""
    monkeypatch.setattr('langgraph.pregel._retry.time.sleep', lambda seconds: None)

    def install(route='text', classify=None, retrieve=None, sql=None, llm=None) -> dict:
        fakes = {
            'classify': classify or Flaky(RouteDecision(route=route, reason='secret reason')),
            'retrieve': retrieve or Flaky([DOC]),
            'sql': sql or Flaky(SQL_OK),
            'llm': llm or Flaky(AIMessage('Storms could disrupt operations.')),
        }
        monkeypatch.setattr(classifier, 'get_classifier', lambda: RunnableLambda(lambda m: fakes['classify']()))
        monkeypatch.setattr(tools, 'text_retriever', lambda: RunnableLambda(lambda q: fakes['retrieve']()))
        monkeypatch.setattr(tools, 'answer_with_sql', fakes['sql'])
        monkeypatch.setattr(answer, 'answer_llm', lambda: RunnableLambda(lambda m: fakes['llm']()))
        return fakes
    return install
