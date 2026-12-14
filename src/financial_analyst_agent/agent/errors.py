"""Errores de los nodos: captura tras el reintento y mensajes para el usuario.

`RetryPolicy` solo reintenta si el nodo lanza la excepción, así que el nodo no
puede capturarla en el primer intento. `guard` la deja pasar mientras quede un
reintento y la guarda en el estado cuando ya no queda (o si no es transitoria).
No se usa el `error_handler` de `add_node`: después de él no se recorren las
aristas del nodo que falló, y el grafo terminaría sin pasar por `answer`.

El estado solo guarda textos fijos (`NodeFailure`): el mensaje de la excepción
puede traer rutas o datos internos, así que va únicamente al log.

`guard` nunca captura `GraphInterrupt`, la excepción con la que `interrupt()`
pausa el grafo. LangGraph tampoco la reintenta.
"""

import logging
from collections.abc import Callable

from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime

from financial_analyst_agent.agent.limits import (
    CHROMA_ERRORS,
    DUCKDB_ERRORS,
    MAX_ATTEMPTS,
    is_transient,
)
from financial_analyst_agent.agent.state import AgentState, NodeFailure

logger = logging.getLogger(__name__)

# Nombre de cada nodo para el usuario.
TOOL_LABELS = {
    'classify': 'question classifier',
    'retrieve_text': '10-K text search',
    'query_sql': 'financial figures query',
    'answer': 'answer writer',
}

# (qué falló, qué puede hacer el usuario)
MODEL_DOWN = (
    'the local model (Ollama) did not respond',
    'Check that Ollama is running, then try again.',
)
INDEX_DOWN = (
    'the 10-K search index is not available',
    'Check that the index has been built, then try again.',
)
INDEX_EMPTY = (
    'the 10-K search index is empty',
    'Build it with `poetry run index_chunks`, then try again.',
)
DATABASE_DOWN = (
    'the financials database could not be opened',
    'Check that the financial data has been loaded, then try again.',
)
SQL_FAILED = (
    'no valid query was found after several attempts',
    'Try rephrasing the question with the bank, the metric and the year.',
)
SQL_UNSAFE = (
    'the generated query was rejected by the safety checks',
    'Ask for a figure by bank, metric and year.',
)
# No es un fallo técnico, pero `answer` lo explica por el mismo camino.
NOT_APPROVED = (
    'it was not approved',
    'To run it, ask the question again and reply "yes" when asked for approval.',
)
UNCLEAR = ('the type of question could not be determined', 'Try rephrasing the question.')
UNEXPECTED = (
    'an unexpected error occurred',
    'Try again; if it keeps failing, check the application log.',
)

LAST_ERROR = 'Último error: '  # prefijo de `answer_with_sql` al agotar los intentos
DATABASE_ERROR_NAMES = tuple(cls.__name__ for cls in DUCKDB_ERRORS)


class EmptyIndexError(RuntimeError):
    """La colección de Chroma no tiene chunks. No es transitorio: no se reintenta."""


# =============================================================================
def failure(node: str, reason: tuple[str, str]) -> NodeFailure:
    return NodeFailure(node=node, cause=reason[0], hint=reason[1])


def failure_from_exception(node: str, exc: Exception) -> NodeFailure:
    """Texto fijo según el nodo y el tipo de excepción, sin el mensaje original."""
    if isinstance(exc, EmptyIndexError):
        return failure(node, INDEX_EMPTY)
    if isinstance(exc, CHROMA_ERRORS) or (node == 'retrieve_text' and is_transient(exc)):
        return failure(node, INDEX_DOWN)
    if isinstance(exc, DUCKDB_ERRORS) or (
        node == 'query_sql' and isinstance(exc, FileNotFoundError)
    ):
        return failure(node, DATABASE_DOWN)
    if is_transient(exc):
        return failure(node, MODEL_DOWN)
    if node == 'classify' and isinstance(exc, ValueError):  # salida que no se puede parsear
        return failure(node, UNCLEAR)
    return failure(node, UNEXPECTED)


def failure_from_sql(error: str) -> NodeFailure:
    """Texto fijo para el error que devuelve (sin lanzarlo) la herramienta SQL."""
    last = error.rsplit(LAST_ERROR, 1)[-1]
    if last.startswith('UnsafeSQLError'):
        return failure('query_sql', SQL_UNSAFE)
    if last.startswith(DATABASE_ERROR_NAMES):
        return failure('query_sql', DATABASE_DOWN)
    return failure('query_sql', SQL_FAILED)


# =============================================================================
def describe(item: NodeFailure) -> str:
    result = 'was not run' if item['cause'] == NOT_APPROVED[0] else 'failed'
    return f'The {TOOL_LABELS[item["node"]]} {result}: {item["cause"]}. {item["hint"]}'


def failure_answer(failures: list[NodeFailure]) -> str:
    """Respuesta fija cuando no se pudo responder nada."""
    return '\n'.join(['I could not answer this question.', *(f'- {describe(f)}' for f in failures)])


def incomplete_note(failures: list[NodeFailure]) -> str:
    """Nota fija al final de una respuesta parcial."""
    return '\n'.join(['Note: this answer is incomplete.', *(f'- {describe(f)}' for f in failures)])


# =============================================================================
def guard(name: str, node: Callable[[AgentState], AgentState]) -> Callable:
    """Envuelve un nodo para que su error final vaya al estado y no tumbe el grafo."""

    # Sin functools.wraps: LangGraph lee la firma para saber si pasar `runtime`.
    def run(state: AgentState, runtime: Runtime) -> AgentState:
        try:
            return node(state)
        except GraphBubbleUp:  # `interrupt()` (GraphInterrupt): es una pausa, no un error
            raise
        except Exception as exc:
            attempt = runtime.execution_info.node_attempt
            if is_transient(exc) and attempt < MAX_ATTEMPTS:
                logger.warning(
                    'Node %s failed (attempt %d of %d), retrying: %s: %s',
                    name,
                    attempt,
                    MAX_ATTEMPTS,
                    type(exc).__name__,
                    exc,
                )
                raise
            logger.exception('Node %s failed on attempt %d', name, attempt)
            item = failure_from_exception(name, exc)
            update: AgentState = {'error': [item]}
            if name == 'answer':  # es el último nodo: tiene que dejar una respuesta
                update['answer'] = failure_answer([*(state.get('error') or []), item])
            return update

    return run
