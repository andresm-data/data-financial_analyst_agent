"""Preguntas de ejemplo de los botones del demo, una por ruta esperada.

Son inventadas: una prueba comprueba que no se parecen a ninguna de
`eval/questions.csv`, para no contaminar la evaluación.
"""

from financial_analyst_agent.agent.schemas import Route

EXAMPLES: dict[Route, tuple[str, str]] = {  # ruta esperada: (texto del botón, pregunta)
    'text': (
        'Text: Truist cybersecurity',
        'What cybersecurity threats does Truist describe in its 2024 10-K?',
    ),
    'numbers': (
        'Figures: Goldman Sachs deposits',
        'What deposits did Goldman Sachs hold at the end of 2020?',
    ),
    'both': (
        'Both: Morgan Stanley net income',
        'How much net income did Morgan Stanley report for 2024, '
        'and what reasons does its 10-K give for the change?',
    ),
}
