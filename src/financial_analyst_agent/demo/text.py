"""Texto del modelo o del usuario, listo para `st.markdown`."""

import re

# `$`: Streamlit lee `$...$` como una fórmula de LaTeX, y las cifras en dólares van a pares.
# `[`: abre enlaces, imágenes remotas y directivas de color (`:red[...]`).
# `~`: dos cifras aproximadas ("~5 ... ~6") salen tachadas.
# `\`: si no se escapa, un `\$` del texto original volvería a activar el `$`.
SPECIAL = re.compile(r'([\\$\[~])')


def escape_markdown(text: str) -> str:
    """Escapa lo que cambiaría el texto y deja el formato inofensivo (listas, negrita)."""
    return SPECIAL.sub(r'\\\1', text)
