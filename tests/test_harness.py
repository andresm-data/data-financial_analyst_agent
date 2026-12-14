"""Pruebas del arnés de `conftest.py`: bloqueo de red, entorno limpio y dobles de modelo."""

import os
import socket

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import ValidationError

from financial_analyst_agent import llm
from financial_analyst_agent.agent.schemas import RouteDecision
from tests.conftest import (
    OLLAMA_VARS,
    SECRET_VARS,
    CountingFakeListChatModel,
    FakeStructuredModel,
    NetworkBlockedError,
    route,
)


def expect_blocked(network, call) -> None:
    """Comprueba que `call` choca con el bloqueo y vacía el registro para no fallar al final."""
    with pytest.raises(Exception) as info:
        call()
    assert network.blocked, 'the call did not reach the network lock'
    chain, exc = [], info.value
    while exc is not None:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    assert any(isinstance(e, NetworkBlockedError) for e in chain), chain
    network.blocked.clear()


def test_outgoing_connections_are_blocked(network):
    expect_blocked(network, lambda: socket.create_connection(('192.0.2.1', 443), timeout=1))


def test_name_resolution_is_blocked(network):
    expect_blocked(network, lambda: socket.getaddrinfo('api.openai.com', 443))


def test_a_real_ollama_model_cannot_be_called(network):
    model = llm.get_llm()  # crear el cliente no conecta; invocarlo sí
    expect_blocked(network, lambda: model.invoke('Hi'))


def test_a_local_server_registered_by_the_test_is_allowed(network):
    with socket.create_server(('127.0.0.1', 0)) as server:
        network.allow(server.getsockname())
        with socket.create_connection(server.getsockname(), timeout=1):
            pass
    assert network.blocked == []


def test_secrets_profile_and_ollama_address_are_removed_from_the_environment():
    for name in (*SECRET_VARS, *OLLAMA_VARS, llm.PROFILE_ENV):
        assert name not in os.environ
    assert os.environ['LANGFUSE_TRACING_ENABLED'] == 'false'


# =============================================================================
def test_fake_list_chat_model_has_no_structured_output():
    """Por eso el clasificador necesita `FakeStructuredModel`."""
    with pytest.raises(NotImplementedError):
        FakeListChatModel(responses=['x']).with_structured_output(RouteDecision)


def test_structured_double_returns_replies_in_order_and_counts_calls():
    model = FakeStructuredModel([route('text'), {'route': 'numbers', 'reason': 'r'}, None])
    chain = model.with_structured_output(RouteDecision)
    assert chain.invoke('a').route == 'text'
    assert chain.invoke('b') == RouteDecision(route='numbers', reason='r')
    assert chain.invoke('c') is None
    assert chain.invoke('d') is None  # la última respuesta se repite
    assert model.calls == ['a', 'b', 'c', 'd']


def test_structured_double_validates_routes_and_raises_exceptions():
    chain = FakeStructuredModel([{'route': 'weather', 'reason': 'r'}]).with_structured_output(
        RouteDecision
    )
    with pytest.raises(ValidationError):
        chain.invoke('q')
    with pytest.raises(ConnectionError):
        FakeStructuredModel([ConnectionError('down')]).with_structured_output(RouteDecision).invoke(
            'q'
        )


def test_counting_fake_chat_model_counts_calls():
    model = CountingFakeListChatModel(responses=['one', 'two'])
    assert model.calls == 0
    assert [model.invoke('a').content, model.invoke('b').content] == ['one', 'two']
    assert model.calls == 2
