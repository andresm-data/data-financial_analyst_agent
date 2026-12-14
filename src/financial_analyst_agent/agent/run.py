"""Entrada del agente: `run_agent(question)` y `resume_agent(thread_id, decision)`.

Ejecutan el grafo con `RECURSION_LIMIT` pasos como máximo y ningún error llega
como excepción a quien los llama. El detalle técnico queda en el log
`financial_analyst_agent.agent.run`. Devuelven una de estas dos cosas:

- el estado final, con `answer` (y sin `status`);
- si el grafo se detuvo para pedir aprobación, un `NeedsApproval`: `status`
  ("needs_approval"), `thread_id`, `question` y `message`, sin `answer`. Se
  continúa con `resume_agent(thread_id, "yes")`; cualquier otra respuesta rechaza.

La aprobación está apagada por defecto (`config/agent.yaml`). Si hay claves de
Langfuse, cada ejecución envía una traza (ver `financial_analyst_agent.observability`).

Uso: `poetry run python -m financial_analyst_agent.agent.run "pregunta"`
"""

import logging
import sys
import uuid
from typing import Literal, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from financial_analyst_agent.agent.approval import (
    APPROVE,
    REJECT,
    is_approved,
    load_require_sql_approval,
)
from financial_analyst_agent.agent.graph import build_graph
from financial_analyst_agent.agent.limits import RECURSION_LIMIT
from financial_analyst_agent.agent.state import AgentState
from financial_analyst_agent.observability import flush, with_tracing

logger = logging.getLogger(__name__)

NEEDS_APPROVAL = 'needs_approval'

RECURSION_MESSAGE = (
    'I could not answer this question: the agent reached its step limit and stopped. '
    'Please try a simpler question, for example about one bank and one year.'
)
UNEXPECTED_MESSAGE = (
    'I could not answer this question: the agent stopped because of an unexpected error. '
    'Please try again; if it keeps failing, check the application log.'
)
NOTHING_TO_RESUME = (
    'There is no question waiting for approval with this id, so nothing was run. '
    'It may have been answered already, or the application was restarted. '
    'Please ask the question again.'
)


class NeedsApproval(TypedDict):
    """Lo que se devuelve cuando el grafo espera la decisión de una persona."""

    status: Literal['needs_approval']
    thread_id: str
    question: str
    message: str


# =============================================================================
def make_config(thread_id: str, recursion_limit: int) -> dict:
    return {'configurable': {'thread_id': thread_id}, 'recursion_limit': recursion_limit}


def invoke(
    graph_input: AgentState | Command, question: str, config: dict
) -> AgentState | NeedsApproval:
    """Ejecuta o reanuda el grafo hasta la respuesta final o hasta la pausa."""
    state = build_graph().invoke(graph_input, with_tracing(config))
    if pauses := state.get('__interrupt__'):
        return NeedsApproval(
            status=NEEDS_APPROVAL,
            thread_id=config['configurable']['thread_id'],
            question=question,
            message=pauses[0].value,
        )
    return state


def error_state(question: str, exc: Exception) -> AgentState:
    """Registra la excepción y devuelve un estado con un mensaje fijo."""
    if isinstance(exc, GraphRecursionError):
        logger.error('Step limit reached', exc_info=exc)
        return {'question': question, 'answer': RECURSION_MESSAGE}
    logger.error('Unexpected error while running the graph', exc_info=exc)
    return {'question': question, 'answer': UNEXPECTED_MESSAGE}


# =============================================================================
def run_agent(
    question: str,
    recursion_limit: int = RECURSION_LIMIT,
    require_sql_approval: bool | None = None,
) -> AgentState | NeedsApproval:
    """Responde una pregunta, o devuelve `NeedsApproval`; nunca lanza una excepción.

    `require_sql_approval` cambia el ajuste de `config/agent.yaml` solo para esta
    ejecución. Con None se usa el del archivo.
    """
    try:
        if require_sql_approval is None:
            require_sql_approval = load_require_sql_approval()
        graph_input: AgentState = {
            'question': question,
            'require_sql_approval': require_sql_approval,
        }
        return invoke(graph_input, question, make_config(str(uuid.uuid4()), recursion_limit))
    except Exception as exc:  # última barrera: los nodos ya manejan sus propios errores
        return error_state(question, exc)


def resume_agent(
    thread_id: str,
    decision: str,
    recursion_limit: int = RECURSION_LIMIT,
) -> AgentState | NeedsApproval:
    """Continúa una ejecución en pausa. Solo "yes" aprueba; nunca lanza una excepción.

    Antes comprueba que haya una pausa pendiente: con un `thread_id` desconocido,
    LangGraph empezaría una ejecución nueva y vacía. La decisión se convierte en
    "yes" o "no" porque LangGraph trata de forma especial None y los diccionarios.
    """
    question = ''
    try:
        config = make_config(thread_id, recursion_limit)
        snapshot = build_graph().get_state(config)
        question = snapshot.values.get('question', '')
        if not snapshot.interrupts:
            logger.warning('Nothing to resume for thread_id=%s', thread_id)
            return {'question': question, 'answer': NOTHING_TO_RESUME}
        resume = APPROVE if is_approved(decision) else REJECT
        return invoke(Command(resume=resume), question, config)
    except Exception as exc:
        return error_state(question, exc)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    result = run_agent(' '.join(sys.argv[1:]) or 'What were Citigroup total deposits in 2022?')
    if result.get('status') == NEEDS_APPROVAL:
        print(result['message'])
        try:
            decision = input('> ')
        except EOFError:  # sin terminal no hay quien apruebe
            decision = REJECT
        result = resume_agent(result['thread_id'], decision)
    print(result['answer'])
    flush()


# =============================================================================
if __name__ == '__main__':
    main()
