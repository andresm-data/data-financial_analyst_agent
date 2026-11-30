"""Pruebas del tiempo de espera de Ollama, con un servidor que nunca responde."""
import socket
import threading

import httpx
import pytest

from financial_analyst_agent import llm
from financial_analyst_agent.agent import classifier
from financial_analyst_agent.agent import errors as e
from financial_analyst_agent.agent.run import run_agent


@pytest.fixture
def hung_ollama(monkeypatch):
    """Servidor local que acepta conexiones y se queda callado; devuelve las aceptadas."""
    server = socket.create_server(('127.0.0.1', 0))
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
