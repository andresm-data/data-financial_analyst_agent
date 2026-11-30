"""Captura de errores de los nodos, después del reintento de LangGraph.

`RetryPolicy` solo reintenta si el nodo lanza la excepción, así que el nodo no
puede capturarla en el primer intento. `guard` la deja pasar mientras quede un
reintento y la guarda en el estado cuando ya no queda (o si no es transitoria).
No se usa el `error_handler` de `add_node`: después de él no se recorren las
aristas del nodo que falló, y el grafo terminaría sin pasar por `answer`.
"""
import logging
from collections.abc import Callable

from langgraph.runtime import Runtime

from financial_analyst_agent.agent.limits import MAX_ATTEMPTS, is_transient
from financial_analyst_agent.agent.state import AgentState

logger = logging.getLogger(__name__)


# =============================================================================
def join_errors(*errors: str | None) -> str | None:
    """Une los errores de varios nodos (ruta `both`) sin perder ninguno."""
    found = [e for e in errors if e]
    return ' | '.join(found) if found else None


def guard(name: str, node: Callable[[AgentState], AgentState]) -> Callable:
    """Envuelve un nodo para que su error final vaya al estado y no tumbe el grafo."""
    # Sin functools.wraps: LangGraph lee la firma para saber si pasar `runtime`.
    def run(state: AgentState, runtime: Runtime) -> AgentState:
        try:
            return node(state)
        except Exception as exc:
            attempt = runtime.execution_info.node_attempt
            if is_transient(exc) and attempt < MAX_ATTEMPTS:
                logger.warning('Node %s failed (attempt %d of %d), retrying: %s: %s',
                               name, attempt, MAX_ATTEMPTS, type(exc).__name__, exc)
                raise
            logger.exception('Node %s failed on attempt %d', name, attempt)
            return {'error': join_errors(state.get('error'), f'{name} failed: {type(exc).__name__}')}

    return run
