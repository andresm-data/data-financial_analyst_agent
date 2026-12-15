"""Enrutamiento del agente con los nodos reales y modelos falsos.

`get_llm` se sustituye donde se usa (clasificador, nodo `answer` y cadenas de
SQL) con `fake_models`; el retriever es un doble con un chunk fijo y el SQL se
ejecuta en una base DuckDB temporal. Nada llama a Ollama, Chroma ni la base real.
"""

from functools import partial

import duckdb
import pytest
from langchain_core.runnables import RunnableLambda

from financial_analyst_agent.agent import classifier as clf
from financial_analyst_agent.agent import errors as e
from financial_analyst_agent.agent import graph as g
from financial_analyst_agent.agent import run, tools
from financial_analyst_agent.agent.answer import NO_CONTEXT, numbers
from financial_analyst_agent.agent.refuse import refuse_message
from financial_analyst_agent.agent.schemas import ROUTES
from financial_analyst_agent.rag.prompt import NO_ANSWER
from financial_analyst_agent.sql import db, tool
from tests.conftest import DOC, route

TEXT_ANSWER = 'Storms could disrupt operations (Citigroup | FY2024 | Risk Factors).'
SQL = "SELECT company, value FROM financials WHERE company = 'JPM'"
GRAPH_NODES = {'classify', 'retrieve_text', 'query_sql', 'answer', 'refuse'}

EXPECTED_ORDER = {
    'text': ['classify', 'retrieve_text', 'answer'],
    'numbers': ['classify', 'query_sql', 'answer'],
    'both': ['classify', 'retrieve_text', 'query_sql', 'answer'],
    'out_of_scope': ['classify', 'refuse'],
}


@pytest.fixture
def agent(fake_models, monkeypatch, tmp_path):
    """Instala modelos falsos, un retriever con `docs` y la herramienta SQL sobre una base temporal."""
    monkeypatch.setattr('langgraph.pregel._retry.time.sleep', lambda seconds: None)
    path = tmp_path / 'tiny.duckdb'
    with duckdb.connect(str(path)) as con:
        con.execute('CREATE TABLE financials (company VARCHAR, value DOUBLE)')
        con.execute("INSERT INTO financials VALUES ('JPM', 1.5)")

    def install(classifier_replies, answer_replies=(TEXT_ANSWER,), docs=(DOC,), sql_replies=(SQL,)):
        models = fake_models(classifier_replies, answer_replies, sql_replies)
        monkeypatch.setattr(tools, 'text_retriever', lambda: RunnableLambda(lambda q: list(docs)))
        monkeypatch.setattr(
            tools,
            'answer_with_sql',
            partial(tool.answer_with_sql, connect=partial(db.connect, path)),
        )
        return models

    return install


def stream(question: str = 'q') -> tuple[list[str], dict]:
    """Orden de los nodos y estado final, con los nodos reales del grafo."""
    order, state = [], {'question': question, 'require_sql_approval': False}
    for update in g.make_graph().stream(state, stream_mode='updates'):
        for node, values in update.items():
            order.append(node)
            for key, value in (values or {}).items():
                state[key] = state.get(key, []) + value if key == 'error' else value
    return order, state


# =============================================================================
# Función de enrutamiento: todas las rutas de ROUTES tienen destino
@pytest.mark.parametrize('name', ROUTES)
def test_every_route_in_ROUTES_has_a_destination_node(name):
    target = g.CLASSIFY_TARGETS[g.route_after_classify({'route': name})]
    assert target in GRAPH_NODES
    assert target == g.ROUTE_TARGETS[name]


def test_classifier_error_routes_to_answer_whatever_the_route():
    assert g.CLASSIFY_TARGETS[g.route_after_classify({'route': 'text', 'error': [{}]})] == 'answer'


# =============================================================================
# Nodo `classify` con el doble estructurado
@pytest.mark.parametrize('name', ROUTES)
def test_classify_returns_each_valid_route_and_its_reason(fake_models, name):
    models = fake_models([route(name, f'because {name}')])
    assert clf.classify({'question': 'q?'}) == {'route': name, 'route_reason': f'because {name}'}
    assert len(models.classifier.calls) == 1
    assert models.classifier.calls[0][-1].content == 'Question: q?'


@pytest.mark.parametrize(
    'reply, calls',
    [
        ({'route': 'weather', 'reason': 'not a route'}, 1),  # ruta inválida: no se reintenta
        (None, 1),  # salida sin parsear: no se reintenta
        (ConnectionError('Ollama is down'), 2),  # transitorio: un reintento y para
    ],
    ids=['invalid-route', 'unparseable', 'model-down'],
)
def test_classifier_failure_writes_the_error_and_goes_to_answer(agent, reply, calls):
    models = agent([reply])
    order, state = stream()

    assert order == ['classify', 'answer']
    assert [item['node'] for item in state['error']] == ['classify']
    assert state['answer'] == e.failure_answer(state['error'])
    assert 'route' not in state
    assert len(models.classifier.calls) == calls
    assert models.answer.calls == 0


# =============================================================================
# Grafo completo: orden de nodos por ruta
@pytest.mark.parametrize('name', ROUTES)
def test_full_graph_visits_the_expected_nodes(agent, name):
    models = agent([route(name)])
    order, state = stream()

    assert order == EXPECTED_ORDER[name]
    assert 'error' not in state
    assert len(models.classifier.calls) == 1
    assert models.answer.calls == (0 if name == 'out_of_scope' else 1)
    assert models.sql.calls == (1 if name in ('numbers', 'both') else 0)


def test_numbers_route_runs_the_generated_sql_on_the_temporary_database(agent):
    agent([route('numbers')], answer_replies=['JPM reported 1.5 (financials table).'])
    _, state = stream()
    assert state['rows'] == [{'company': 'JPM', 'value': 1.5}]
    assert state['sql'].endswith('LIMIT 100')
    assert state['answer'].startswith('JPM reported 1.5')


# =============================================================================
# Caminos sin contexto: no llaman al modelo de respuesta
def test_refuse_does_not_call_the_answer_model(agent):
    models = agent([route('out_of_scope')])
    _, state = stream('Should I buy Citigroup shares?')
    assert state['answer'] == refuse_message()
    assert models.answer.calls == 0 and models.sql.calls == 0


def test_answer_without_context_does_not_call_the_model(agent):
    models = agent([route('text')], answer_replies=['Deposits were 999 billion [1].'], docs=())
    order, state = stream('Which risks does Citigroup describe?')
    assert order == EXPECTED_ORDER['text']
    assert state['answer'] == NO_CONTEXT
    assert models.answer.calls == 0
    assert numbers(state['answer']) <= numbers('10-K') and '[1]' not in state['answer']


def test_answer_with_a_sql_error_and_no_text_does_not_call_the_model(agent):
    models = agent(
        [route('numbers')],
        answer_replies=['Deposits were 999 billion.'],
        sql_replies=['DROP TABLE financials'],
    )
    order, state = stream()
    assert order == EXPECTED_ORDER['numbers']
    assert [item['node'] for item in state['error']] == ['query_sql']
    assert state['answer'] == e.failure_answer(state['error'])
    assert models.answer.calls == 0
    assert '999' not in state['answer']


def test_partial_answer_drops_figures_that_are_not_in_the_context(agent):
    """Ruta `both` con el SQL rechazado: el texto sí llega, la cifra inventada no se muestra.

    El filtro solo actúa en respuestas parciales (con algún error), como en `answer.py`.
    """
    models = agent(
        [route('both')],
        answer_replies=['Net income was USD 12.7 billion.'],
        sql_replies=['DROP TABLE financials'],
    )
    order, state = stream()
    assert order == EXPECTED_ORDER['both']
    assert models.answer.calls == 1
    assert '12.7' not in state['answer']
    assert state['answer'].startswith(NO_ANSWER)
    assert state['answer'].endswith(e.incomplete_note(state['error']))


# =============================================================================
# run_agent
def test_low_recursion_limit_returns_the_clear_message(agent):
    agent([route('both')])
    state = run.run_agent('q', recursion_limit=2, require_sql_approval=False)  # no lanza
    assert state['answer'] == run.RECURSION_MESSAGE


def test_run_agent_answers_with_the_real_graph_and_fake_models(agent):
    models = agent(
        [route('both')], answer_replies=['JPM reported 1.5 and storms could disrupt operations.']
    )
    state = run.run_agent('q', require_sql_approval=False)
    assert state['route'] == 'both' and state['rows'] == [{'company': 'JPM', 'value': 1.5}]
    assert models.answer.calls == 1


# =============================================================================
# Reintentos de SQL con el modelo falso
def test_sql_succeeds_on_the_first_repair(agent):
    models = agent([route('numbers')], sql_replies=['SELECT nope FROM financials', SQL])
    result = tools.answer_with_sql('q')
    assert result['error'] is None and result['attempts'] == 2
    assert models.sql.calls == 2


def test_sql_stops_after_two_repairs(agent):
    models = agent([route('numbers')], sql_replies=['SELECT nope FROM financials'] * 3 + [SQL])
    result = tools.answer_with_sql('q')
    assert result['attempts'] == 3 == tool.MAX_RETRIES + 1
    assert 'falló tras 3 intentos' in result['error']
    assert models.sql.calls == 3
