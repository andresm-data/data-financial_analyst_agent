"""Pruebas de `get_llm`: perfiles de models.yaml y tiempo de espera de Ollama."""

import logging
import socket
import threading

import httpx
import pytest

from financial_analyst_agent import llm
from financial_analyst_agent.agent import classifier
from financial_analyst_agent.agent import errors as e
from financial_analyst_agent.agent.run import run_agent


@pytest.fixture(autouse=True)
def fresh_llm(monkeypatch):
    """Sin caché de modelos, sin leer el .env real y sin LLM_PROFILE heredado."""
    monkeypatch.setattr(llm, 'load_dotenv', lambda *args, **kwargs: None)
    monkeypatch.delenv(llm.PROFILE_ENV, raising=False)
    llm.clear_cache()
    yield
    llm.clear_cache()


@pytest.fixture
def hung_ollama(monkeypatch, network):
    """Servidor local que acepta conexiones y se queda callado; devuelve las aceptadas.

    Es la única dirección a la que el bloqueo de red (`conftest.network`) deja conectar.
    """
    server = socket.create_server(('127.0.0.1', 0))
    network.allow(server.getsockname())
    accepted = []

    def accept():
        while True:
            try:
                accepted.append(server.accept()[0])
            except OSError:  # servidor cerrado
                return

    threading.Thread(target=accept, daemon=True).start()
    monkeypatch.setenv('OLLAMA_BASE_URL', f'http://127.0.0.1:{server.getsockname()[1]}')
    monkeypatch.setattr(llm, 'READ_TIMEOUT', 0.2)
    yield accepted
    server.shutdown(socket.SHUT_RDWR)
    server.close()
    for connection in accepted:
        connection.close()


@pytest.mark.parametrize('json_mode', [False, True])
def test_get_llm_sets_the_timeouts(json_mode):
    timeout = llm.get_llm(json_mode=json_mode)._client._client.timeout
    assert (timeout.read, timeout.connect) == (llm.READ_TIMEOUT, llm.CONNECT_TIMEOUT) == (300, 10)


def test_hung_ollama_raises_a_timeout(hung_ollama):
    with pytest.raises(httpx.ReadTimeout):
        llm.get_llm().invoke('Hi')


def test_hung_ollama_gets_one_retry_and_a_clear_answer(hung_ollama, monkeypatch):
    """El clasificador real contra el servidor colgado, sin la caché de `get_classifier`."""
    monkeypatch.setattr('langgraph.pregel._retry.time.sleep', lambda seconds: None)
    monkeypatch.setattr(classifier, 'get_classifier', classifier.get_classifier.__wrapped__)
    state = run_agent('How much profit did Truist report for 2020?')
    assert state['error'] == [e.failure('classify', e.MODEL_DOWN)]
    assert state['answer'] == e.failure_answer(state['error'])
    assert len(hung_ollama) == 2


# =============================================================================
def test_default_profile_is_local_and_reproduces_the_previous_model():
    assert llm.resolve_profile() == 'local'
    model = llm.get_llm()
    assert type(model).__name__ == 'ChatOllama'
    assert (model.model, model.temperature, model.format, model.num_ctx) == (
        'llama3.2:3b',
        0,
        None,
        None,
    )
    assert model.base_url == llm.DEFAULT_BASE_URL
    assert llm.get_llm(json_mode=True).format == 'json'


def test_profile_comes_from_argument_then_env_then_yaml(monkeypatch):
    monkeypatch.setenv(llm.PROFILE_ENV, '')
    assert llm.resolve_profile() == 'local'  # vacía = sin definir
    monkeypatch.setenv(llm.PROFILE_ENV, 'local_phi')
    assert llm.resolve_profile() == 'local_phi'
    assert llm.resolve_profile('local') == 'local'
    assert llm.model_name() == 'phi4-mini'


def test_unknown_profile_lists_the_available_ones():
    with pytest.raises(
        llm.LLMConfigError, match="Unknown LLM profile 'gpt'.*local, local_phi, local_alt, api"
    ):
        llm.get_llm('gpt')


def test_missing_api_key_names_the_variable(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(llm.LLMConfigError, match='needs the environment variable OPENAI_API_KEY'):
        llm.get_llm('api')


def test_api_profile_builds_openai_without_calling_it(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-not-real')
    model = llm.get_llm('api')
    assert type(model).__name__ == 'ChatOpenAI'
    assert (model.model_name, model.temperature) == ('gpt-6-luna', 0)
    assert llm.get_llm('api', json_mode=True).model_kwargs == {
        'response_format': {'type': 'json_object'}
    }


def test_models_are_cached_and_logged_once_per_profile(caplog):
    with caplog.at_level(logging.INFO, logger=llm.__name__):
        assert llm.get_llm() is llm.get_llm()
        llm.get_llm(json_mode=True)
    assert [r.getMessage() for r in caplog.records] == [
        'LLM profile=local provider=ollama model=llama3.2:3b temperature=0'
    ]


def test_no_secret_in_models_yaml():
    text = llm.MODELS_FILE.read_text(encoding='utf-8')
    assert 'sk-' not in text and 'api_key:' not in text
