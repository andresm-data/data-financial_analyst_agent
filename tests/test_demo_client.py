"""Pruebas del cliente del demo con `httpx.MockTransport`: sin API, red ni Streamlit."""

import json

import httpx
import pytest

from financial_analyst_agent.demo import client
from financial_analyst_agent.demo.examples import EXAMPLES
from financial_analyst_agent.demo.text import escape_markdown
from financial_analyst_agent.disclaimer import DISCLAIMER
from tests.test_classifier import MAX_SIMILARITY, eval_questions, max_similarity

ANSWER = {
    'answer': f'Net income was USD 1.5 billion.\n\n{DISCLAIMER}',
    'route': 'numbers',
    'sources': [],
    'sql': 'SELECT 1',
    'latency_ms': 1200,
}
HEALTH = {
    'status': 'ok',
    'graph_loaded': True,
    'text_index_loaded': True,
    'database_found': True,
    'missing': [],
    'require_sql_approval': False,
}


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    monkeypatch.delenv(client.API_URL_ENV, raising=False)
    monkeypatch.delenv(client.TIMEOUT_ENV, raising=False)


def reply(status: int = 200, **kwargs) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(status, **kwargs))


def failing(exc: Exception) -> httpx.MockTransport:
    def handler(request):
        raise exc

    return httpx.MockTransport(handler)


# =============================================================================
# ask
def test_ask_sends_only_the_question_and_returns_the_answer():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=ANSWER)

    result = client.ask('What was it?', httpx.MockTransport(handler))

    assert result.status == 'ok'
    assert result.response.answer == ANSWER['answer']
    assert result.response.sql == 'SELECT 1'
    assert [(r.method, str(r.url)) for r in requests] == [('POST', 'http://127.0.0.1:8000/ask')]
    assert json.loads(requests[0].content) == {'question': 'What was it?'}


@pytest.mark.parametrize(
    'code, status',
    [
        (422, 'invalid_question'),
        (500, 'server_error'),
        (503, 'not_ready'),
        (504, 'timeout'),
        (404, 'bad_response'),
        (302, 'bad_response'),
    ],
)
def test_ask_turns_error_codes_into_fixed_messages(code, status):
    result = client.ask('q', reply(code, json={'detail': 'Traceback: /home/secret'}))
    assert (result.status, result.response) == (status, None)
    assert result.message == client.MESSAGES[status]


@pytest.mark.parametrize(
    'exc, status',
    [
        (httpx.ConnectError('[Errno 111] refused'), 'unreachable'),
        (httpx.ConnectTimeout('internal detail'), 'unreachable'),
        (httpx.RemoteProtocolError('internal detail'), 'unreachable'),
        (httpx.ReadTimeout('internal detail'), 'timeout'),
    ],
)
def test_ask_hides_the_text_of_network_errors(exc, status):
    result = client.ask('q', failing(exc))
    assert result == client.AskResult(status=status, message=client.MESSAGES[status])


@pytest.mark.parametrize(
    'body',
    [
        b'<html>not the API</html>',
        b'',
        b'[]',
        b'{"answer": "no latency"}',
        json.dumps({**ANSWER, 'route': 'unknown'}).encode(),
    ],
)
def test_ask_rejects_a_malformed_answer(body):
    assert client.ask('q', reply(content=body)).status == 'bad_response'


@pytest.mark.parametrize('url', ['localhost:8000', 'not a url', 'http://127.0.0.1:port'])
def test_a_wrong_api_url_is_reported_as_unreachable(monkeypatch, url):
    monkeypatch.setenv(client.API_URL_ENV, url)
    assert client.ask('q').status == 'unreachable'
    assert not client.get_health().reachable


def test_api_url_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv(client.API_URL_ENV, 'http://127.0.0.1:9000/')
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(200, json=ANSWER)

    client.ask('q', httpx.MockTransport(handler))
    assert urls == ['http://127.0.0.1:9000/ask']


def test_default_timeout_is_longer_than_the_one_of_the_api():
    from financial_analyst_agent.api import DEFAULT_REQUEST_TIMEOUT

    assert client.ask_timeout() > DEFAULT_REQUEST_TIMEOUT


@pytest.mark.parametrize(
    'raw, expected', [('65', 65.0), ('', 250.0), ('abc', 250.0), ('-1', 250.0), ('nan', 250.0)]
)
def test_timeout_comes_from_the_environment(monkeypatch, raw, expected):
    monkeypatch.setenv(client.TIMEOUT_ENV, raw)
    assert client.ask_timeout() == expected


# =============================================================================
# get_health
def test_health_without_problems():
    assert client.get_health(reply(json=HEALTH)) == client.HealthResult(reachable=True)


def test_health_lists_missing_data():
    health = client.get_health(reply(json={**HEALTH, 'missing': ['figures database: not found']}))
    assert health == client.HealthResult(reachable=True, problems=('figures database: not found',))


def test_health_503_keeps_the_detail():
    body = {**HEALTH, 'status': 'unavailable', 'missing': ['agent graph: not loaded']}
    assert client.get_health(reply(503, json=body)).problems == ('agent graph: not loaded',)


def test_health_unavailable_without_detail_is_still_a_problem():
    body = {**HEALTH, 'status': 'unavailable'}
    assert client.get_health(reply(503, json=body)).problems == (client.MESSAGES['not_ready'],)


def test_health_when_the_api_is_down():
    health = client.get_health(failing(httpx.ConnectError('internal detail')))
    assert health == client.HealthResult(
        reachable=False, problems=(client.MESSAGES['unreachable'],)
    )


@pytest.mark.parametrize('transport', [reply(404), reply(content=b'hello')])
def test_health_from_something_that_is_not_the_api(transport):
    assert client.get_health(transport).problems == (client.MESSAGES['bad_response'],)


# =============================================================================
# escape_markdown
@pytest.mark.parametrize(
    'text, expected',
    [
        ('from $5.2 billion to $6.1 billion', r'from \$5.2 billion to \$6.1 billion'),
        ('$$x$$', r'\$\$x\$\$'),
        (r'already \$5 and \$6', r'already \\\$5 and \\\$6'),
        ('~5% and ~6%', r'\~5% and \~6%'),
        ('![x](http://host/a.png)', r'!\[x](http://host/a.png)'),
        ('Sources:\n  - JPM | FY2024', 'Sources:\n  - JPM | FY2024'),
        ('', ''),
    ],
)
def test_escape_markdown(text, expected):
    assert escape_markdown(text) == expected


# =============================================================================
# Preguntas de ejemplo
def test_examples_are_not_evaluation_questions():
    assert set(EXAMPLES) == {'text', 'numbers', 'both'}
    questions = eval_questions()
    for _, example in EXAMPLES.values():
        assert max_similarity(example, questions)[0] <= MAX_SIMILARITY
