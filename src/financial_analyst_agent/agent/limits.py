"""Límites del agente: pasos del grafo y reintento de los nodos.

El reintento lo hace LangGraph (`RetryPolicy`, uno solo) y únicamente ante
fallos transitorios de infraestructura: los de `TRANSIENT_ERRORS` y los
errores 5xx de Ollama. No se reintentan:

- los errores de programación (TypeError, KeyError, ...) ni una salida del
  modelo que no se puede parsear: con temperatura 0 saldría lo mismo;
- un archivo que no existe (FileNotFoundError): no es transitorio;
- los errores de SQL y los rechazos `UnsafeSQLError`: `answer_with_sql` no los
  lanza, los devuelve en `error` tras sus propios reintentos.
"""

import chromadb.errors
import duckdb
import httpx
import ollama
from langgraph.types import RetryPolicy

# Pasos máximos del grafo por pregunta. La ruta más larga (`both`) usa 4.
RECURSION_LIMIT = 10

# Intentos por nodo: el primero y un solo reintento.
MAX_ATTEMPTS = 2

# Conexión con Ollama o tiempo de espera. El cliente de Ollama lanza
# ConnectionError, o los errores de httpx cuando la respuesta va en streaming.
OLLAMA_ERRORS: tuple[type[Exception], ...] = (
    ConnectionError,
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)
# InternalError es el error de Chroma ante fallos de su base (p. ej. bloqueada).
CHROMA_ERRORS: tuple[type[Exception], ...] = (chromadb.errors.InternalError,)
# Abrir o leer la base. Los errores de SQL (BinderException, ...) no están.
DUCKDB_ERRORS: tuple[type[Exception], ...] = (duckdb.ConnectionException, duckdb.IOException)

TRANSIENT_ERRORS = OLLAMA_ERRORS + CHROMA_ERRORS + DUCKDB_ERRORS


# =============================================================================
def is_transient(exc: Exception) -> bool:
    """True si tiene sentido repetir el nodo: un fallo de infraestructura pasajero."""
    if isinstance(exc, ollama.ResponseError):  # 404 (modelo sin descargar) no es transitorio
        return exc.status_code >= 500
    return isinstance(exc, TRANSIENT_ERRORS)


RETRY_POLICY = RetryPolicy(max_attempts=MAX_ATTEMPTS, retry_on=is_transient)
