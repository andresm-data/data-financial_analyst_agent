"""Pruebas de la API con TestClient: el agente, Chroma y el modelo se sustituyen."""

import threading
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from financial_analyst_agent import api, llm
from financial_analyst_agent.agent import errors as e
from financial_analyst_agent.agent import tools
from financial_analyst_agent.agent.answer import NO_CONTEXT
from financial_analyst_agent.agent.refuse import refuse_message
from financial_analyst_agent.agent.run import NEEDS_APPROVAL
from financial_analyst_agent.api_models import AskResponse
from financial_analyst_agent.disclaimer import DISCLAIMER, with_disclaimer
from tests.conftest import DOC, route

TEXT_STATE = {
    'question': 'q',
    'route': 'text',
    'answer': 'Storms could disrupt operations.',
    'sql': None,
    'sources': [
        {
            'company': 'Citigroup',
            'fiscal_year': 2024,
            'section': 'Risk Factors',
            'source_file': 'f.txt',
            'label': 'x',
            'text': 'Storms could disrupt our operations.',
        }
    ],
}


@pytest.fixture
def calls(monkeypatch):
    """Arranque sin cargar nada real; `run_agent` devuelve lo que ponga cada prueba."""
    record = {'kwargs': [], 'result': TEXT_STATE}

    def fake_run_agent(question, **kwargs):
        record['kwargs'].append({'question': question, **kwargs})
        if isinstance(record['result'], Exception):
            raise record['result']
        return record['result']

    monkeypatch.setattr(api, 'run_agent', fake_run_agent)
    monkeypatch.setattr(api, 'build_graph', lambda: object())
    monkeypatch.setattr(api, 'get_llm', lambda: None)
    monkeypatch.setattr(api, 'text_retriever', lambda: None)
    monkeypatch.setattr(api, 'flush', lambda: None)
    return record


@pytest.fixture
def client(calls):
    with TestClient(api.app) as test_client:  # `with` ejecuta el lifespan
        yield test_client


# =============================================================================
def test_ask_returns_a_validated_response_without_sql_approval(client, calls):
    response = client.post('/ask', json={'question': '  Which risks does Citigroup describe?  '})
    assert response.status_code == 200
    body = response.json()
    assert body['route'] == 'text' and body['sql'] is None
    assert body['sources'] == [
        {'company': 'Citigroup', 'year': 2024, 'section': 'Risk Factors', 'source_file': 'f.txt'}
    ]
    assert isinstance(body['latency_ms'], int) and body['latency_ms'] >= 0
    assert calls['kwargs'] == [
        {'question': 'Which risks does Citigroup describe?', 'require_sql_approval': False}
    ]


def test_expected_agent_failures_are_normal_answers(client, calls):
    calls['result'] = {'question': 'q', 'answer': 'I could not answer this question.\n- ...'}
    response = client.post('/ask', json={'question': 'Something odd'})
    assert response.status_code == 200
    assert response.json()['route'] is None and response.json()['sources'] == []


@pytest.mark.parametrize(
    'payload',
    [
        {'question': ''},
        {'question': '   '},
        {'question': 'a' * 1001},
        {'question': 5},
        {},
        {'question': 'Hi', 'extra': 1},
    ],
)
def test_invalid_requests_get_422_and_do_not_run_the_agent(client, calls, payload):
    assert client.post('/ask', json=payload).status_code == 422
    assert calls['kwargs'] == []


@pytest.mark.parametrize(
    'result',
    [
        RuntimeError('boom at /home/user/secret/path.py'),
        {'status': NEEDS_APPROVAL, 'thread_id': 't', 'question': 'q', 'message': 'm'},
    ],
)
def test_unexpected_errors_give_a_generic_500(client, calls, result, caplog):
    calls['result'] = result
    response = client.post('/ask', json={'question': 'What were Citigroup deposits in 2019?'})
    assert response.status_code == 500
    assert response.json() == {'detail': api.INTERNAL_ERROR}
    assert 'Traceback' not in response.text and '/home/' not in response.text
    assert 'Unexpected error while answering /ask' in caplog.text  # el detalle queda en el log


def test_health_reports_the_profile_without_calling_the_agent(client, calls):
    response = client.get('/health')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'ok' and body['graph_loaded'] and body['text_index_loaded']
    assert body['require_sql_approval'] is False
    assert body['profile'] and body['provider'] and body['model']
    assert 'api_key_env' not in body
    assert calls['kwargs'] == []


def test_without_the_graph_health_and_ask_answer_503(calls, monkeypatch):
    def broken():
        raise RuntimeError('cannot build')

    monkeypatch.setattr(api, 'build_graph', broken)
    with TestClient(api.app) as client:
        health = client.get('/health')
        assert health.status_code == 503 and health.json()['graph_loaded'] is False
        assert client.post('/ask', json={'question': 'Hi'}).status_code == 503
    assert calls['kwargs'] == []


def test_a_failed_index_preload_does_not_stop_the_api(calls, monkeypatch):
    def empty():
        raise RuntimeError('empty index')

    monkeypatch.setattr(api, 'text_retriever', empty)
    with TestClient(api.app) as client:
        body = client.get('/health').json()
    assert body['graph_loaded'] is True and body['text_index_loaded'] is False


def test_health_lists_what_is_missing_without_failing(calls, monkeypatch, tmp_path):
    """Clon limpio: sin índice ni DuckDB la API arranca y /health dice qué falta."""

    def empty():
        raise RuntimeError('empty index')

    monkeypatch.setattr(api, 'text_retriever', empty)
    monkeypatch.setattr(api, 'DB_PATH', tmp_path / 'finance.duckdb')
    with TestClient(api.app) as client:
        response = client.get('/health')
        assert response.status_code == 200 and response.json()['status'] == 'ok'
        body = response.json()
        assert body['database_found'] is False and body['text_index_loaded'] is False
        assert body['missing'] == [api.MISSING_TEXT_INDEX, api.MISSING_DATABASE]
        assert str(tmp_path) not in response.text  # sin rutas absolutas

        (tmp_path / 'finance.duckdb').touch()  # la base se comprueba en cada llamada
        body = client.get('/health').json()
        assert body['database_found'] is True and body['missing'] == [api.MISSING_TEXT_INDEX]


def test_health_missing_is_empty_when_everything_is_ready(client, monkeypatch, tmp_path):
    (tmp_path / 'finance.duckdb').touch()
    monkeypatch.setattr(api, 'DB_PATH', tmp_path / 'finance.duckdb')
    body = client.get('/health').json()
    assert body['database_found'] is True and body['missing'] == []


def test_health_without_the_graph_lists_it_as_missing(calls, monkeypatch):
    def broken():
        raise RuntimeError('cannot build')

    monkeypatch.setattr(api, 'build_graph', broken)
    with TestClient(api.app) as client:
        assert api.MISSING_GRAPH in client.get('/health').json()['missing']


def test_openapi_page_lists_both_endpoints_with_examples(client):
    schema = client.get('/openapi.json').json()
    assert {'/ask', '/health'} <= set(schema['paths'])
    assert schema['components']['schemas']['AskRequest']['examples']


# =============================================================================
# Casos añadidos: métodos no permitidos y la API sobre el agente real con modelos falsos
@pytest.mark.parametrize('method, path', [('get', '/ask'), ('post', '/health')])
def test_wrong_method_gets_405(client, calls, method, path):
    assert getattr(client, method)(path).status_code == 405
    assert calls['kwargs'] == []


@pytest.fixture
def real_agent(fake_models, monkeypatch):
    """La API con el `lifespan`, `run_agent` y el grafo reales; modelos y retriever falsos.

    No se carga Chroma, el reranker ni un modelo de Ollama: el bloqueo de red de
    `conftest.network` haría fallar la prueba si algo lo intentara.
    """
    models = fake_models(
        [route('text', 'Asks about risks.')], answer_replies=['Storms could disrupt operations.']
    )
    retriever = RunnableLambda(lambda q: [DOC])
    monkeypatch.setattr(api, 'get_llm', lambda: models.answer)
    monkeypatch.setattr(api, 'text_retriever', lambda: retriever)
    monkeypatch.setattr(tools, 'text_retriever', lambda: retriever)
    monkeypatch.setattr(api, 'flush', lambda: None)
    with TestClient(api.app) as test_client:
        yield test_client, models


def test_health_on_the_real_app_does_not_call_any_model(real_agent):
    client, models = real_agent
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok' and response.json()['graph_loaded'] is True
    assert models.classifier.calls == [] and models.answer.calls == 0


def test_ask_through_the_real_agent_returns_a_valid_AskResponse(real_agent):
    client, models = real_agent
    response = client.post('/ask', json={'question': 'Which risks does Citigroup describe?'})

    assert response.status_code == 200
    body = AskResponse.model_validate(response.json())
    assert body.answer.startswith('Storms could disrupt operations.')
    assert body.route == 'text' and body.sql is None
    assert [s.company for s in body.sources] == ['Citigroup']
    assert isinstance(body.latency_ms, int) and body.latency_ms >= 0
    assert len(models.classifier.calls) == 1 and models.answer.calls == 1


# =============================================================================
# Aviso legal: una vez en cada respuesta del agente, nunca en los errores HTTP
SQL_STATE = {'question': 'q', 'route': 'numbers', 'answer': 'Net income was $1.0.', 'sql': 'S'}
AGENT_STATES = {
    'text': TEXT_STATE,
    'numbers': SQL_STATE,
    'both': {**TEXT_STATE, 'route': 'both', 'sql': 'S', 'answer': 'Both parts.'},
    'out_of_scope': {'question': 'q', 'route': 'out_of_scope', 'answer': refuse_message()},
    'classifier_failed': {
        'question': 'q',
        'answer': e.failure_answer([e.failure('classify', e.MODEL_DOWN)]),
    },
    'no_context': {'question': 'q', 'route': 'text', 'answer': NO_CONTEXT, 'sources': []},
    'already_has_it': {**SQL_STATE, 'answer': with_disclaimer('Net income was $1.0.')},
}


def test_with_disclaimer_appends_it_once_and_is_idempotent():
    once = with_disclaimer('Net income was $1.0.  \n')
    assert once == f'Net income was $1.0.\n\n{DISCLAIMER}'
    assert with_disclaimer(once) == once
    assert with_disclaimer(with_disclaimer(with_disclaimer('x'))).count(DISCLAIMER) == 1
    assert with_disclaimer('') == DISCLAIMER


@pytest.mark.parametrize('name', AGENT_STATES)
def test_every_agent_answer_carries_the_disclaimer_exactly_once(client, calls, name):
    calls['result'] = AGENT_STATES[name]
    response = client.post('/ask', json={'question': 'Any question'})
    assert response.status_code == 200
    answer = response.json()['answer']
    assert answer.count(DISCLAIMER) == 1 and answer.endswith(DISCLAIMER)
    assert answer.startswith(AGENT_STATES[name]['answer'].removesuffix(DISCLAIMER).rstrip())


@pytest.mark.parametrize(
    'replies, expected_route',
    [([route('out_of_scope', 'advice')], 'out_of_scope'), ([None], None)],
    ids=['refusal', 'classifier_output_unparseable'],
)
def test_the_real_agent_refusal_and_classifier_failure_carry_it(
    fake_models, monkeypatch, replies, expected_route
):
    models = fake_models(replies)
    monkeypatch.setattr(api, 'get_llm', lambda: models.answer)
    monkeypatch.setattr(api, 'text_retriever', lambda: None)
    monkeypatch.setattr(api, 'flush', lambda: None)
    with TestClient(api.app) as client:
        response = client.post('/ask', json={'question': 'Should I sell my bank shares now?'})
    body = response.json()
    assert response.status_code == 200 and body['route'] == expected_route
    assert body['answer'].count(DISCLAIMER) == 1
    if expected_route == 'out_of_scope':
        assert body['answer'] == with_disclaimer(refuse_message())
    assert models.answer.calls == 0  # ni el rechazo ni el fallo llaman al modelo de respuesta


def test_http_errors_do_not_carry_the_disclaimer(client, calls):
    assert DISCLAIMER not in client.post('/ask', json={'question': ''}).text  # 422
    calls['result'] = RuntimeError('boom')
    assert DISCLAIMER not in client.post('/ask', json={'question': 'Hi'}).text  # 500


# =============================================================================
# Límite por petición
@pytest.fixture
def slow_agent(calls, monkeypatch):
    """`run_agent` que no termina hasta que la prueba lo suelta (o 5 s)."""
    release = threading.Event()
    finished = threading.Event()

    def slow_run_agent(question, **kwargs):
        release.wait(5)
        finished.set()
        return TEXT_STATE

    monkeypatch.setattr(api, 'run_agent', slow_run_agent)
    yield release, finished
    release.set()


def test_a_slow_agent_gets_a_clear_504_and_the_api_stays_healthy(slow_agent, monkeypatch, caplog):
    release, finished = slow_agent
    monkeypatch.setenv(api.TIMEOUT_ENV, '0.2')
    with TestClient(api.app) as client:
        started = time.perf_counter()
        response = client.post('/ask', json={'question': 'Which risks does Citigroup describe?'})
        elapsed = time.perf_counter() - started

        assert response.status_code == 504
        assert response.json() == {'detail': api.TIMED_OUT}
        assert 'timed out' in api.TIMED_OUT.lower()
        assert 'Traceback' not in response.text and '/home/' not in response.text
        assert DISCLAIMER not in response.text
        assert 0.2 <= elapsed < 3
        assert client.get('/health').status_code == 200

        release.set()  # el hilo abandonado termina y lo deja en el log
        assert finished.wait(5)
    assert '/ask timed out after 0.2 s' in caplog.text


def test_a_normal_request_is_not_affected_by_the_limit(client, calls, monkeypatch):
    monkeypatch.setenv(api.TIMEOUT_ENV, '0.2')
    response = client.post('/ask', json={'question': 'Which risks does Citigroup describe?'})
    assert response.status_code == 200
    assert response.json()['answer'].startswith(TEXT_STATE['answer'])


@pytest.mark.parametrize(
    'raw, expected',
    [
        (None, 400.0),
        ('', 400.0),
        ('0.2', 0.2),
        ('90', 90.0),
        ('abc', 400.0),
        ('0', 400.0),
        ('-5', 400.0),
        ('nan', 400.0),
        ('inf', 400.0),
        ('9999', api.MAX_REQUEST_TIMEOUT),
    ],
)
def test_the_limit_is_read_from_the_environment(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(api.TIMEOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(api.TIMEOUT_ENV, raw)
    assert api.request_timeout_seconds() == expected


# Por defecto (400 s) manda READ_TIMEOUT, que es menor.
@pytest.mark.parametrize('raw, expected', [(None, llm.READ_TIMEOUT), ('30', 30.0)])
def test_startup_caps_the_ollama_client_timeout_only_while_the_api_runs(
    calls, monkeypatch, raw, expected
):
    if raw is None:
        monkeypatch.delenv(api.TIMEOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(api.TIMEOUT_ENV, raw)
    assert llm.read_timeout() == llm.READ_TIMEOUT  # run_agent y la evaluación: sin tope
    with TestClient(api.app):
        timeout = llm.get_llm()._client._client.timeout  # crear el cliente no conecta
        assert llm.read_timeout() == timeout.read == expected
        assert timeout.connect == llm.CONNECT_TIMEOUT
    assert llm.read_timeout() == llm.READ_TIMEOUT
