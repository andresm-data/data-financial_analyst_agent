"""Fixtures compartidas: bloqueo de red, entorno limpio, dobles de modelo y mocks del agente.

Todas las pruebas corren sin Ollama, OpenAI, Langfuse, Chroma en disco ni el
DuckDB real. Tres fixtures automáticas lo garantizan:

- `network`: cualquier conexión de red falla con `NetworkBlockedError`, y si
  una prueba lo intentó, la prueba falla al terminar (aunque el código la haya
  capturado, como hace `errors.guard` con todo error de un nodo).
- `clean_env`: sin claves de OpenAI ni de Langfuse, sin `LLM_PROFILE` ni las
  direcciones de Ollama (`OLLAMA_BASE_URL`, `OLLAMA_HOST`) y sin leer
  el `.env` del disco (que podría volver a poner las claves).
- `fresh_caches`: sin modelos, clasificador, cadenas de SQL, retriever ni reranker
  cacheados entre pruebas.

Los dobles de modelo (`FakeStructuredModel`, `CountingFakeListChatModel`) y la
fixture `fake_models` reemplazan `get_llm` en los módulos que lo usan. La
fixture `mocks` cambia directamente lo que llaman los nodos.
"""

import socket
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from financial_analyst_agent import llm, observability
from financial_analyst_agent.agent import answer, classifier, tools
from financial_analyst_agent.agent.schemas import RouteDecision
from financial_analyst_agent.rag import rerank
from financial_analyst_agent.sql import chain as sql_chain
from financial_analyst_agent.sql import tool as sql_tool

DOC = Document(
    page_content='Storms could disrupt our operations.',
    metadata={
        'company': 'Citigroup',
        'fiscal_year': 2024,
        'section': 'risk_factors',
        'section_title': 'Risk Factors',
        'source_file': 'f.htm',
    },
)
SQL_OK = {'sql': 'SELECT 1', 'columns': ['x'], 'rows': [{'x': 1.5}], 'error': None, 'attempts': 1}
ALWAYS = 10**6

SECRET_VARS = ('OPENAI_API_KEY', *observability.KEY_VARS, *observability.BASE_URL_VARS)
# Direcciones de Ollama heredadas de la terminal: cambiarían lo que prueban algunos tests.
OLLAMA_VARS = ('OLLAMA_BASE_URL', 'OLLAMA_HOST')


# =============================================================================
# Bloqueo de red
class NetworkBlockedError(RuntimeError):
    """Una prueba intentó salir a la red (Ollama, OpenAI, Langfuse, Hugging Face...)."""


@dataclass
class Network:
    """Estado del bloqueo: direcciones permitidas e intentos bloqueados."""

    allowed: set[tuple[str, int]] = field(default_factory=set)
    blocked: list[str] = field(default_factory=list)

    def allow(self, address: tuple[str, int]) -> None:
        """Permite conectar a un servidor local que la propia prueba levantó."""
        self.allowed.add((address[0], address[1]))

    def check(self, family: int, address) -> None:
        if family == socket.AF_UNIX:  # sockets locales del sistema, no red
            return
        if (address[0], address[1]) in self.allowed:
            return
        self.blocked.append(f'connect to {address[0]}:{address[1]}')
        raise NetworkBlockedError(
            f'Network access is blocked in tests (connect to {address[0]}:{address[1]}). '
            'Replace the model, retriever or client with a test double.'
        )


@pytest.fixture(autouse=True)
def network(monkeypatch):
    """Bloquea `connect` y la resolución de nombres no locales en todas las pruebas."""
    state = Network()
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def connect(sock, address):
        state.check(sock.family, address)
        return real_connect(sock, address)

    def connect_ex(sock, address):
        state.check(sock.family, address)
        return real_connect_ex(sock, address)

    def getaddrinfo(host, *args, **kwargs):
        if host not in (None, 'localhost', '127.0.0.1', '::1'):
            state.blocked.append(f'resolve {host}')
            raise NetworkBlockedError(f'Network access is blocked in tests (resolve {host}).')
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, 'connect', connect)
    monkeypatch.setattr(socket.socket, 'connect_ex', connect_ex)
    monkeypatch.setattr(socket, 'getaddrinfo', getaddrinfo)
    yield state
    if state.blocked:
        pytest.fail(f'The test tried to reach the network: {state.blocked}', pytrace=False)


# =============================================================================
# Entorno y cachés
@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Sin claves, perfil ni dirección de Ollama heredados, sin `.env` y sin trazas de Langfuse."""
    for name in (*SECRET_VARS, *OLLAMA_VARS, llm.PROFILE_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, 'load_dotenv', lambda *args, **kwargs: None)
    monkeypatch.setattr(observability, 'load_dotenv', lambda *args, **kwargs: None)
    monkeypatch.setenv(observability.ENABLED_VAR, 'false')


# Las funciones originales, guardadas al importar: algunas pruebas las sustituyen
# con monkeypatch y la limpieza final corre antes de que se restauren.
CACHED = (
    classifier.get_classifier,
    answer.answer_llm,
    sql_tool.sql_chain,
    sql_tool.repair_chain,
    tools.text_retriever,
    rerank.get_reranker,
    observability.handler_factory,
)


def clear_caches() -> None:
    llm.set_read_timeout_cap(None)  # la API lo fija al arrancar
    llm.clear_cache()
    for function in CACHED:
        function.cache_clear()


@pytest.fixture(autouse=True)
def fresh_caches():
    """`get_llm` está cacheado por perfil: cada prueba empieza y termina sin modelos."""
    clear_caches()
    yield
    clear_caches()


# =============================================================================
# Dobles de modelo
class FakeStructuredModel:
    """Doble del modelo del clasificador: solo implementa `with_structured_output`.

    `FakeListChatModel` no lo implementa (lanza `NotImplementedError`). Cada
    llamada devuelve la siguiente respuesta de la lista (la última se repite): un `RouteDecision`, un
    dict (se valida contra el esquema, así que una ruta inválida lanza
    `ValidationError`), `None` (salida que no se pudo parsear) o una excepción,
    que se lanza. `calls` guarda los mensajes de cada llamada.
    """

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list = []

    def with_structured_output(self, schema, method=None, **kwargs) -> Runnable:
        def run(messages):
            self.calls.append(messages)
            if not self.responses:
                raise AssertionError('FakeStructuredModel has no responses left')
            reply = self.responses[0] if len(self.responses) == 1 else self.responses.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            return schema.model_validate(reply) if isinstance(reply, dict) else reply

        return RunnableLambda(run)

    def invoke(self, *args, **kwargs):
        raise AssertionError('FakeStructuredModel only supports with_structured_output')


class CountingFakeListChatModel(FakeListChatModel):
    """`FakeListChatModel` que cuenta las llamadas, para comprobar caminos sin modelo."""

    calls: int = 0

    def _call(self, *args, **kwargs) -> str:
        self.calls += 1
        return super()._call(*args, **kwargs)


def route(name: str, reason: str = 'fake reason') -> RouteDecision:
    return RouteDecision(route=name, reason=reason)


@pytest.fixture
def fake_models(monkeypatch):
    """Reemplaza `get_llm` donde se usa: clasificador, nodo `answer` y cadenas de SQL.

    Uso: `models = fake_models([route('text')], answer_replies=['...'])`. Devuelve
    los dobles para contar llamadas (`models.answer.calls`, ...).
    """

    def install(
        # Evaluated once on purpose: the default RouteDecision is never mutated.
        classifier_replies=(route('text'),),  # noqa: B008
        answer_replies=('fake answer',),
        sql_replies=('SELECT 1',),
    ):
        models = SimpleNamespace(
            classifier=FakeStructuredModel(classifier_replies),
            answer=CountingFakeListChatModel(responses=list(answer_replies)),
            sql=CountingFakeListChatModel(responses=list(sql_replies)),
        )
        monkeypatch.setattr(classifier, 'get_llm', lambda *a, **k: models.classifier)
        monkeypatch.setattr(answer, 'get_llm', lambda *a, **k: models.answer)
        monkeypatch.setattr(sql_chain, 'get_llm', lambda *a, **k: models.sql)
        clear_caches()
        return models

    return install


# =============================================================================
# Mocks de lo que llaman los nodos (pruebas de reintentos y fallos)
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
        monkeypatch.setattr(
            classifier, 'get_classifier', lambda: RunnableLambda(lambda m: fakes['classify']())
        )
        monkeypatch.setattr(
            tools, 'text_retriever', lambda: RunnableLambda(lambda q: fakes['retrieve']())
        )
        monkeypatch.setattr(tools, 'answer_with_sql', fakes['sql'])
        monkeypatch.setattr(answer, 'answer_llm', lambda: RunnableLambda(lambda m: fakes['llm']()))
        return fakes

    return install
