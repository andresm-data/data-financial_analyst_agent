"""Modelo de lenguaje local servido por Ollama, usado desde LangChain.

Requiere el servidor de Ollama en marcha y el modelo descargado:

    ollama pull llama3.2:3b

La URL del servidor se lee de OLLAMA_BASE_URL en el `.env` del paquete; si no
está definida se usa la de Ollama por defecto (http://localhost:11434).
"""
import os

import httpx
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from financial_analyst_agent.ingest.download_10k import ENV_FILE

MODEL_NAME = 'llama3.2:3b'
DEFAULT_BASE_URL = 'http://localhost:11434'

# Sin límite, una llamada a un Ollama colgado no termina nunca. La respuesta
# llega en streaming, así que READ_TIMEOUT limita el silencio entre datos, no
# la duración total. El mayor silencio es la espera del primer token: medido en
# CPU el 30 Nov, 92 s con el prompt más largo de `answer` y 130 s con 2579
# tokens (~50 ms por token, unos 205 s estimados para una ventana de 4096).
READ_TIMEOUT = 300.0    # segundos
CONNECT_TIMEOUT = 10.0  # segundos


def get_llm(temperature: float = 0.0, json_mode: bool = False) -> ChatOllama:
    """Devuelve el chat de llama3.2:3b conectado al servidor local de Ollama.

    Con `json_mode`, Ollama obliga al modelo a responder con JSON válido. Si
    Ollama no contesta a tiempo, la llamada lanza un `httpx.TimeoutException`.
    """
    load_dotenv(ENV_FILE)
    base_url = os.getenv('OLLAMA_BASE_URL') or DEFAULT_BASE_URL

    return ChatOllama(
        model=MODEL_NAME, base_url=base_url, temperature=temperature,
        format='json' if json_mode else None,
        client_kwargs={'timeout': httpx.Timeout(READ_TIMEOUT, connect=CONNECT_TIMEOUT)},
    )


def main() -> None:
    """Hace una pregunta de prueba al modelo local e imprime la respuesta."""
    question = 'In one sentence, what is a 10-K annual report?'
    answer = get_llm().invoke(question)

    print(f'Pregunta: {question}')
    print(f'Respuesta ({MODEL_NAME}): {answer.content}')


# =============================================================================
if __name__ == '__main__':
    main()
