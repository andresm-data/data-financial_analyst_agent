"""Entrada única del agente: `run_agent(question)`.

Ejecuta el grafo con `RECURSION_LIMIT` pasos como máximo y siempre devuelve un
estado con `answer`: ningún error llega como excepción a quien lo llama. El
detalle técnico queda en el log `financial_analyst_agent.agent.run`.

Uso: `poetry run python -m financial_analyst_agent.agent.run "pregunta"`
"""
import logging
import sys

from langgraph.errors import GraphRecursionError

from financial_analyst_agent.agent.graph import build_graph
from financial_analyst_agent.agent.limits import RECURSION_LIMIT
from financial_analyst_agent.agent.state import AgentState

logger = logging.getLogger(__name__)

RECURSION_MESSAGE = (
    'I could not answer this question: the agent reached its step limit and stopped. '
    'Please try a simpler question, for example about one bank and one year.'
)
UNEXPECTED_MESSAGE = (
    'I could not answer this question: the agent stopped because of an unexpected error. '
    'Please try again; if it keeps failing, check the application log.'
)


# =============================================================================
def run_agent(question: str, recursion_limit: int = RECURSION_LIMIT) -> AgentState:
    """Responde una pregunta y devuelve el estado final; nunca lanza una excepción."""
    try:
        return build_graph().invoke({'question': question}, {'recursion_limit': recursion_limit})
    except GraphRecursionError:
        logger.exception('Step limit reached (recursion_limit=%d)', recursion_limit)
        return {'question': question, 'answer': RECURSION_MESSAGE}
    except Exception:  # última barrera: los nodos ya manejan sus propios errores
        logger.exception('Unexpected error while running the graph')
        return {'question': question, 'answer': UNEXPECTED_MESSAGE}


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    print(run_agent(' '.join(sys.argv[1:]) or 'What were Citigroup total deposits in 2022?')['answer'])


# =============================================================================
if __name__ == '__main__':
    main()
