"""Modelo de chat del agente, elegido por perfil en config/models.yaml.

El perfil se resuelve en este orden: argumento `profile`, variable de entorno
LLM_PROFILE (también desde el `.env` del paquete) y `default_profile` del YAML.
Así, cambiar de modelo es editar una sola línea del YAML.

Perfiles de Ollama: requieren el servidor en marcha y el modelo descargado
(`ollama pull llama3.2:3b`). La URL se lee de OLLAMA_BASE_URL; si no está
definida se usa http://localhost:11434.

Perfiles de API: la clave se lee de la variable que nombra `api_key_env`
(p. ej. OPENAI_API_KEY en el `.env`, ignorado por git); nunca del YAML.
"""
import logging
import os
from functools import cache
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from financial_analyst_agent.ingest.download_10k import ENV_FILE

logger = logging.getLogger(__name__)

MODELS_FILE = Path(__file__).resolve().parent / 'config' / 'models.yaml'
PROFILE_ENV = 'LLM_PROFILE'
DEFAULT_BASE_URL = 'http://localhost:11434'

# Sin límite, una llamada a un Ollama colgado no termina nunca. La respuesta
# llega en streaming, así que READ_TIMEOUT limita el silencio entre datos, no
# la duración total. El mayor silencio es la espera del primer token: medido en
# CPU el 30 Nov, 92 s con el prompt más largo de `answer` y 130 s con 2579
# tokens (~50 ms por token, unos 205 s estimados para una ventana de 4096).
READ_TIMEOUT = 300.0    # segundos
CONNECT_TIMEOUT = 10.0  # segundos


class LLMConfigError(ValueError):
    """Perfil desconocido o falta la clave de un perfil de API."""


# =============================================================================
@cache
def load_models_config(path: Path = MODELS_FILE) -> dict:
    """Lee models.yaml una sola vez."""
    with path.open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def resolve_profile(profile: str | None = None) -> str:
    """Nombre del perfil: argumento, luego LLM_PROFILE, luego `default_profile`."""
    load_dotenv(ENV_FILE)
    config = load_models_config()
    name = profile or os.getenv(PROFILE_ENV) or config['default_profile']
    if name not in config['profiles']:
        available = ', '.join(config['profiles'])
        raise LLMConfigError(f'Unknown LLM profile {name!r}. Available profiles: {available}')
    return name


def profile_settings(profile: str | None = None) -> dict:
    """Ajustes del perfil resuelto (copia), con su nombre en `name`."""
    name = resolve_profile(profile)
    return {'name': name, **load_models_config()['profiles'][name]}


def model_name(profile: str | None = None) -> str:
    return profile_settings(profile)['model']


def structured_output_method(profile: str | None = None) -> str:
    return profile_settings(profile)['structured_output_method']


# =============================================================================
def get_llm(
    profile: str | None = None, json_mode: bool = False, *, temperature: float | None = None,
) -> BaseChatModel:
    """Modelo de chat del perfil, creado con `init_chat_model` y cacheado.

    Con `json_mode`, el modelo debe responder con JSON válido (en Ollama,
    `format='json'`). Si Ollama no contesta a tiempo, la llamada lanza un
    `httpx.TimeoutException`.

    Raises:
        LLMConfigError: Si el perfil no existe o falta la variable de su clave.
    """
    name = resolve_profile(profile)
    # Temporal: los llamadores aún pasan temperature=0.0, igual a la del perfil.
    if temperature is not None and temperature != profile_settings(name)['temperature']:
        raise LLMConfigError(f'Set the temperature in models.yaml, not in get_llm ({temperature})')
    return _build_llm(name, json_mode)


@cache
def _build_llm(name: str, json_mode: bool) -> BaseChatModel:
    settings = profile_settings(name)
    key_env = settings.get('api_key_env')
    if key_env and not os.getenv(key_env):
        raise LLMConfigError(
            f'LLM profile {name!r} needs the environment variable {key_env}; '
            f'set it in {ENV_FILE.name} or the environment, or choose another profile.'
        )

    kwargs = dict(settings.get('kwargs') or {})
    if json_mode:
        kwargs.update(settings.get('json_kwargs') or {})
    if settings['provider'] == 'ollama':
        kwargs.setdefault('base_url', os.getenv('OLLAMA_BASE_URL') or DEFAULT_BASE_URL)
        kwargs['client_kwargs'] = {'timeout': httpx.Timeout(READ_TIMEOUT, connect=CONNECT_TIMEOUT)}

    llm = init_chat_model(
        settings['model'], model_provider=settings['provider'],
        temperature=settings['temperature'], **kwargs,
    )
    _log_profile_once(name)
    return llm


@cache
def _log_profile_once(name: str) -> None:
    settings = profile_settings(name)
    logger.info('LLM profile=%s provider=%s model=%s temperature=%s',
                name, settings['provider'], settings['model'], settings['temperature'])


# Temporal: nombre del modelo del perfil activo, para los scripts de eval.
MODEL_NAME = model_name()


def clear_cache() -> None:
    """Olvida el YAML y los modelos creados (para pruebas o tras editar el YAML)."""
    load_models_config.cache_clear()
    _build_llm.cache_clear()
    _log_profile_once.cache_clear()


def main() -> None:
    """Hace una pregunta de prueba al modelo del perfil activo e imprime la respuesta."""
    question = 'In one sentence, what is a 10-K annual report?'
    answer = get_llm().invoke(question)

    print(f'Pregunta: {question}')
    print(f'Respuesta ({model_name()}): {answer.content}')


# =============================================================================
if __name__ == '__main__':
    main()
