"""Cliente HTTP de la API para el demo de Streamlit (`demo/app.py`), sin Streamlit.

El demo solo habla con la API (`POST /ask` y `GET /health`), nunca con
`run_agent`: así cada respuesta lleva el aviso legal y respeta el límite de
tiempo del servidor. Los modelos de la respuesta son los de `api_models.py`.

Variables de entorno (ninguna es una clave):

- `API_URL`: dirección de la API (por defecto `http://127.0.0.1:8000`).
- `API_TIMEOUT_SECONDS`: espera máxima de `ask` (250 s por defecto). Debe ser
  algo mayor que `REQUEST_TIMEOUT_SECONDS` de la API (240 s por defecto), para
  que sea la API quien corte, con su 504.

`ask` y `get_health` no lanzan por fallos de red ni por respuestas raras: los
convierten en un resultado con un mensaje fijo, sin el texto de la excepción.
"""

import math
import os
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import ValidationError

from financial_analyst_agent.api_models import MAX_QUESTION_CHARS, AskResponse, HealthResponse

API_URL_ENV = 'API_URL'
DEFAULT_API_URL = 'http://127.0.0.1:8000'
TIMEOUT_ENV = 'API_TIMEOUT_SECONDS'
DEFAULT_TIMEOUT = 250.0
CONNECT_TIMEOUT = 5.0
HEALTH_TIMEOUT = 3.0

Status = Literal[
    'ok', 'invalid_question', 'timeout', 'server_error', 'not_ready', 'unreachable', 'bad_response'
]

MESSAGES: dict[Status, str] = {
    'invalid_question': (
        f'The API did not accept this question. Write between 1 and {MAX_QUESTION_CHARS} characters.'
    ),
    'timeout': (
        'The agent did not answer in time. The local model can be slow on CPU: '
        'wait a moment and try again, or ask a simpler question.'
    ),
    'server_error': 'The API had an internal error. The details are in the API log.',
    'not_ready': 'The API is running, but the agent is not loaded. Check the API log.',
    'unreachable': (
        'Could not reach the API. Check that it is running and that API_URL is correct. '
        'It takes a few seconds to start.'
    ),
    'bad_response': 'The API sent a response that the demo does not understand.',
}

STATUS_BY_CODE: dict[int, Status] = {
    422: 'invalid_question',
    500: 'server_error',
    503: 'not_ready',
    504: 'timeout',
}


# =============================================================================
@dataclass(frozen=True)
class AskResult:
    """Resultado de una pregunta: `response` si `status` es 'ok'; si no, `message`."""

    status: Status
    response: AskResponse | None = None
    message: str = ''


@dataclass(frozen=True)
class HealthResult:
    """Estado de la API: `problems` está vacío si todo está listo."""

    reachable: bool
    problems: tuple[str, ...] = ()


def failure(status: Status) -> AskResult:
    return AskResult(status=status, message=MESSAGES[status])


# =============================================================================
def api_url() -> str:
    return (os.getenv(API_URL_ENV) or '').strip() or DEFAULT_API_URL


def ask_timeout() -> float:
    """`API_TIMEOUT_SECONDS`, o el valor por defecto si falta o no es un número positivo."""
    try:
        value = float(os.getenv(TIMEOUT_ENV) or DEFAULT_TIMEOUT)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if math.isfinite(value) and value > 0 else DEFAULT_TIMEOUT


def api_client(timeout: float, transport: httpx.BaseTransport | None) -> httpx.Client:
    return httpx.Client(
        base_url=api_url(),
        timeout=httpx.Timeout(timeout, connect=min(CONNECT_TIMEOUT, timeout)),
        transport=transport,
    )


def ask(question: str, transport: httpx.BaseTransport | None = None) -> AskResult:
    """Envía una sola pregunta a `POST /ask`. `transport` es para las pruebas."""
    try:
        with api_client(ask_timeout(), transport) as client:
            reply = client.post('/ask', json={'question': question})
    except httpx.ConnectTimeout:
        return failure('unreachable')
    except httpx.TimeoutException:
        return failure('timeout')
    except httpx.HTTPError, httpx.InvalidURL:
        return failure('unreachable')

    if reply.status_code != 200:
        return failure(STATUS_BY_CODE.get(reply.status_code, 'bad_response'))
    try:
        return AskResult(status='ok', response=AskResponse.model_validate_json(reply.content))
    except ValidationError:
        return failure('bad_response')


def get_health(transport: httpx.BaseTransport | None = None) -> HealthResult:
    """Consulta `GET /health` con una espera corta. El 503 también trae el detalle."""
    try:
        with api_client(HEALTH_TIMEOUT, transport) as client:
            reply = client.get('/health')
    except httpx.HTTPError, httpx.InvalidURL:
        return HealthResult(reachable=False, problems=(MESSAGES['unreachable'],))

    if reply.status_code not in (200, 503):
        return HealthResult(reachable=True, problems=(MESSAGES['bad_response'],))
    try:
        health = HealthResponse.model_validate_json(reply.content)
    except ValidationError:
        return HealthResult(reachable=True, problems=(MESSAGES['bad_response'],))
    if health.status != 'ok' and not health.missing:
        return HealthResult(reachable=True, problems=(MESSAGES['not_ready'],))
    return HealthResult(reachable=True, problems=tuple(health.missing))
