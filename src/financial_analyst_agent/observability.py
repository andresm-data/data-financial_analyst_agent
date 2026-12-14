"""Tracing opcional con Langfuse (SDK v5) para las ejecuciones del agente.

Se activa solo si LANGFUSE_PUBLIC_KEY y LANGFUSE_SECRET_KEY están definidas (en
el entorno o en el `.env` del paquete). La URL se lee de LANGFUSE_BASE_URL; si
falta, el SDK usa Langfuse Cloud. Con LANGFUSE_TRACING_ENABLED=false queda
apagado aunque haya claves (así lo dejan las pruebas).

Nunca rompe el agente: sin claves, o si el handler no se puede crear, no hay
callbacks y se registra una línea en el log. Si Langfuse no responde, el SDK
envía las trazas en segundo plano y el agente responde igual.

El id de la traza sale del `thread_id` (`Langfuse.create_trace_id(seed=...)`),
así que la pausa de aprobación y su reanudación quedan en la misma traza. El
SDK no las une solo: con `graph.invoke()` la interrupción no llega como
excepción a su callback.

Ver docs/observability.md.
"""

import logging
import os
from collections.abc import Callable
from functools import cache

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler

from financial_analyst_agent.ingest.download_10k import ENV_FILE
from financial_analyst_agent.llm import resolve_profile

logger = logging.getLogger(__name__)

KEY_VARS = ('LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY')
ENABLED_VAR = 'LANGFUSE_TRACING_ENABLED'
BASE_URL_VARS = ('LANGFUSE_BASE_URL', 'LANGFUSE_HOST')  # LANGFUSE_HOST: obsoleta en v5
CLOUD_URL = 'https://cloud.langfuse.com'
TRACE_NAME = 'financial-analyst-agent'

_last_trace_id: str | None = None


# =============================================================================
@cache
def handler_factory() -> Callable[[str], BaseCallbackHandler] | None:
    """Función que crea el `CallbackHandler` de una traza, o None si el tracing está apagado.

    Se decide una vez por proceso y deja una sola línea en el log.
    """
    load_dotenv(ENV_FILE)
    if os.getenv(ENABLED_VAR, '').strip().lower() == 'false':
        logger.info('Langfuse tracing disabled: %s=false', ENABLED_VAR)
        return None
    missing = [name for name in KEY_VARS if not os.getenv(name, '').strip()]
    if missing:
        logger.warning('Langfuse tracing disabled: %s not set', ', '.join(missing))
        return None
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler
    except Exception as exc:  # el tracing nunca debe impedir que el agente responda
        logger.warning('Langfuse tracing disabled: could not load the SDK (%s)', type(exc).__name__)
        return None

    def make(trace_id: str) -> BaseCallbackHandler:
        return CallbackHandler(trace_context={'trace_id': trace_id})

    make.create_trace_id = Langfuse.create_trace_id
    logger.info('Langfuse tracing enabled, base_url=%s', base_url())
    return make


def tracing_enabled() -> bool:
    return handler_factory() is not None


def base_url() -> str:
    """URL de Langfuse que usará el SDK (no es un secreto)."""
    return next((os.getenv(name) for name in BASE_URL_VARS if os.getenv(name)), CLOUD_URL)


def profile_tag() -> str:
    try:
        return f'llm_profile:{resolve_profile()}'
    except Exception:  # un perfil mal configurado falla después, en el nodo que lo usa
        return 'llm_profile:unknown'


def with_tracing(config: dict) -> dict:
    """Copia de `config` con el callback de Langfuse y sus atributos de traza.

    Añade la etiqueta del perfil del modelo, usa el `thread_id` como sesión y
    deriva de él el id de la traza. Sin tracing devuelve `config` sin cambios.
    """
    global _last_trace_id
    try:
        make = handler_factory()
        thread_id = str(config.get('configurable', {}).get('thread_id') or '')
        if make is None or not thread_id:
            return config
        trace_id = make.create_trace_id(seed=thread_id)
        handler = make(trace_id)
        metadata = {
            **config.get('metadata', {}),
            'langfuse_trace_name': TRACE_NAME,
            'langfuse_tags': [profile_tag()],
            'langfuse_session_id': thread_id,
        }
        _last_trace_id = trace_id
        return {
            **config,
            'callbacks': [*config.get('callbacks', []), handler],
            'metadata': metadata,
        }
    except Exception as exc:
        logger.warning('Langfuse tracing skipped for this run (%s)', type(exc).__name__)
        return config


def last_trace_id() -> str | None:
    """Id de la traza de la última ejecución (para scripts secuenciales)."""
    return _last_trace_id


def flush() -> None:
    """Envía las trazas pendientes. Usar al final de los scripts de vida corta."""
    if not tracing_enabled():
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as exc:
        logger.warning('Langfuse flush failed (%s)', type(exc).__name__)
