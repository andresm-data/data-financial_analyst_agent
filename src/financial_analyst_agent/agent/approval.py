"""Aprobación humana opcional antes de ejecutar SQL.

`query_sql` llama a `sql_approved` como primer paso, antes de llamar al modelo
o de generar SQL: al reanudar, LangGraph repite el nodo desde el principio. Con
la pausa después del SQL, el modelo podría generar otro distinto del aprobado.

Si hace falta aprobación se decide con `require_sql_approval` del estado, no de
la configuración de LangGraph: el estado queda en el checkpoint, así que no se
pierde al reanudar. Si el estado no lo trae, se usa `config/agent.yaml`.

`interrupt()` pausa lanzando `GraphInterrupt`, que hereda de `Exception`: nadie
debe capturarla (`errors.guard` la deja pasar).
"""

import yaml
from langgraph.types import interrupt

from financial_analyst_agent.agent.state import AgentState
from financial_analyst_agent.ingest.download_10k import PACKAGE_DIR

AGENT_CONFIG_FILE = PACKAGE_DIR / 'config' / 'agent.yaml'

APPROVE = 'yes'
REJECT = 'no'


# =============================================================================
def load_require_sql_approval(path=AGENT_CONFIG_FILE) -> bool:
    """Lee el ajuste. Un valor que no sea true/false es un error, no un "apagado"."""
    with open(path, encoding='utf-8') as f:
        value = yaml.safe_load(f)['require_sql_approval']
    if not isinstance(value, bool):
        raise ValueError(f'require_sql_approval must be true or false, got {value!r}')
    return value


def is_approved(decision: object) -> bool:
    """Solo "yes" (sin distinguir mayúsculas ni espacios) aprueba; todo lo demás rechaza."""
    return isinstance(decision, str) and decision.strip().lower() == APPROVE


def approval_message(state: AgentState) -> str:
    """Texto de la pausa. No muestra el SQL, porque todavía no existe."""
    return '\n'.join(
        [
            'Approval needed before querying the financials database.',
            f'Question: {state["question"]}',
            f'Route: {state.get("route")}',
            'If you approve, the agent will generate and run a read-only SQL query. '
            'The SQL is generated after approval, so it is not shown here.',
            f'Reply "{APPROVE}" to approve. Any other reply rejects the query.',
        ]
    )


def sql_approved(state: AgentState) -> bool:
    """Pausa el grafo si hace falta aprobación. True si se puede ejecutar el SQL."""
    required = state.get('require_sql_approval')
    if required is None:
        required = load_require_sql_approval()
    return is_approved(interrupt(approval_message(state))) if required else True
