"""Nodo `refuse`: rechaza con un mensaje fijo, sin llamar al modelo.

Aquí llega la ruta `out_of_scope`: consejo de inversión y predicciones, pero
también peticiones destructivas, de secretos o de otros temas. Por eso el
mensaje dice primero lo que el agente no hace y después ofrece hechos de los
reportes. Las métricas de la oferta se leen de `config/metrics.yaml` y los
ejemplos no llevan cifras de resultados. El motivo del clasificador
(`route_reason`) solo va al log.
"""

import logging
from functools import cache

from financial_analyst_agent.agent.state import AgentState
from financial_analyst_agent.sql.prompt import load_metric_names

logger = logging.getLogger(__name__)

# Temas del texto de los 10-K (Risk Factors y MD&A).
REPORT_TOPICS = 'risks and the reasons behind their results'

# (métrica de metrics.yaml o None, ejemplo). No están en eval/questions.csv (hay una prueba).
EXAMPLES: list[tuple[str | None, str]] = [
    ('NetIncomeLoss', 'How much {metric} did Truist report for 2020?'),
    (None, 'Which climate risks does Goldman Sachs describe in its 2024 10-K?'),
]


# =============================================================================
@cache
def refuse_message() -> str:
    """Mensaje fijo: cada métrica aparece con su primera palabra de uso cotidiano."""
    words = {name: synonyms[0] for name, synonyms in load_metric_names().items()}
    *first, last = words.values()
    examples = [text.format(metric=words.get(metric)) for metric, text in EXAMPLES]
    return '\n'.join(
        [
            'I cannot give investment advice or predictions, and I only answer questions about the '
            "banks' 10-K annual reports.",
            f'I can share facts from those reports: yearly figures ({", ".join(first)} and {last}), '
            f'{REPORT_TOPICS}. For example:',
            *(f'  - {example}' for example in examples),
        ]
    )


def refuse(state: AgentState) -> AgentState:
    """Nodo: devuelve siempre el mismo mensaje y deja el motivo en el log."""
    logger.info(
        'Question refused: route=%s reason=%r', state.get('route'), state.get('route_reason')
    )
    return {'answer': refuse_message()}
