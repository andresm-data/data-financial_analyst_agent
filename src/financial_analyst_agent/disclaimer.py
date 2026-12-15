"""Aviso legal que acompaña cada respuesta que el agente da a un usuario.

Se añade en la capa de presentación (la API y, después, el demo), nunca dentro
del grafo ni de `run_agent`: así las respuestas que miden la evaluación
(RAGAS, comparador numérico, enrutamiento) no cambian.

`with_disclaimer` es idempotente: si el texto ya lleva el aviso, lo devuelve
igual, así que aplicarla dos veces no lo duplica.
"""

DISCLAIMER = (
    'This is not investment advice. Figures come from the reports and may contain errors. '
    'Verify them before making decisions.'
)
SEPARATOR = '\n\n'


def with_disclaimer(answer: str) -> str:
    """La respuesta con el aviso al final, una sola vez."""
    if DISCLAIMER in answer:
        return answer
    body = answer.rstrip()
    return f'{body}{SEPARATOR}{DISCLAIMER}' if body else DISCLAIMER
