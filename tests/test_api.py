"""Pruebas de la API con TestClient: el agente, Chroma y el modelo se sustituyen."""
import pytest
from fastapi.testclient import TestClient

from financial_analyst_agent import api
from financial_analyst_agent.agent.run import NEEDS_APPROVAL

TEXT_STATE = {
    'question': 'q', 'route': 'text', 'answer': 'Storms could disrupt operations.', 'sql': None,
    'sources': [{'company': 'Citigroup', 'fiscal_year': 2024, 'section': 'Risk Factors',
                 'source_file': 'f.txt', 'label': 'x', 'text': 'Storms could disrupt our operations.'}],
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
    assert body['sources'] == [{'company': 'Citigroup', 'year': 2024, 'section': 'Risk Factors',
                                'source_file': 'f.txt'}]
    assert isinstance(body['latency_ms'], int) and body['latency_ms'] >= 0
    assert calls['kwargs'] == [{'question': 'Which risks does Citigroup describe?',
                                'require_sql_approval': False}]


def test_expected_agent_failures_are_normal_answers(client, calls):
    calls['result'] = {'question': 'q', 'answer': 'I could not answer this question.\n- ...'}
    response = client.post('/ask', json={'question': 'Something odd'})
    assert response.status_code == 200
    assert response.json()['route'] is None and response.json()['sources'] == []


@pytest.mark.parametrize('payload', [{'question': '   '}, {'question': 'a' * 1001},
                                     {'question': 5}, {}, {'question': 'Hi', 'extra': 1}])
def test_invalid_requests_get_422_and_do_not_run_the_agent(client, calls, payload):
    assert client.post('/ask', json=payload).status_code == 422
    assert calls['kwargs'] == []


@pytest.mark.parametrize('result', [
    RuntimeError('boom at /home/user/secret/path.py'),
    {'status': NEEDS_APPROVAL, 'thread_id': 't', 'question': 'q', 'message': 'm'},
])
def test_unexpected_errors_give_a_generic_500(client, calls, result, caplog):
    calls['result'] = result
    response = client.post('/ask', json={'question': 'What were Citigroup deposits in 2019?'})
    assert response.status_code == 500
    assert response.json() == {'detail': api.INTERNAL_ERROR}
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


def test_openapi_page_lists_both_endpoints_with_examples(client):
    schema = client.get('/openapi.json').json()
    assert {'/ask', '/health'} <= set(schema['paths'])
    assert schema['components']['schemas']['AskRequest']['examples']
