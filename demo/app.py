"""Demo de chat con Streamlit: un cliente de la API (`POST /ask`), sin lógica del agente.

Arranque, con la API ya en marcha (ver docs/demo.md):
    poetry run streamlit run demo/app.py

La pregunta pendiente se guarda en `st.session_state.pending` y se procesa en
un solo sitio. Mientras hay una pendiente, las entradas quedan desactivadas y
`queue_question` ignora otra pregunta, para no enviar dos a la vez.
"""

import streamlit as st

from financial_analyst_agent.api_models import MAX_QUESTION_CHARS
from financial_analyst_agent.demo import client
from financial_analyst_agent.demo.text import escape_markdown

TITLE = 'Financial Analyst Agent'
INTRO = (
    'Ask about the 10-K annual reports of six US banks (fiscal years 2023 to 2025) '
    'or about their yearly figures.'
)
NO_MEMORY = 'Each question is answered on its own: the agent does not remember earlier messages.'
WAITING = 'The agent is working. On CPU this can take a few minutes...'


# =============================================================================
def queue_question(question: str) -> None:
    """Deja una pregunta pendiente, salvo que ya haya otra en curso."""
    if st.session_state.pending is None:
        st.session_state.pending = question


def queue_typed_question() -> None:
    queue_question(st.session_state.typed_question)


# =============================================================================
def show_question(question: str) -> None:
    with st.chat_message('user'):
        st.markdown(escape_markdown(question))


def show_result(result: client.AskResult) -> None:
    if result.response is None:
        st.error(result.message)
        return
    st.markdown(escape_markdown(result.response.answer))


def show_health(place) -> None:
    """Avisa si la API no responde o le faltan datos."""
    health = client.get_health()
    if not health.problems:
        return
    title = 'The API is not ready:' if not health.reachable else 'The API reports a problem:'
    with place.container():
        st.warning('\n'.join([title, '', *(f'- {problem}' for problem in health.problems)]))


# =============================================================================
st.set_page_config(page_title=TITLE)
st.session_state.setdefault('history', [])  # [(pregunta, AskResult)]
st.session_state.setdefault('pending', None)
pending = st.session_state.pending

st.title(TITLE)
st.caption(INTRO)
st.caption(NO_MEMORY)
health_place = st.empty()

for past_question, past_result in st.session_state.history:
    show_question(past_question)
    with st.chat_message('assistant'):
        show_result(past_result)

st.chat_input(
    'Ask about a bank, in English',
    key='typed_question',
    max_chars=MAX_QUESTION_CHARS,
    disabled=pending is not None,
    on_submit=queue_typed_question,
)

if pending is None:
    show_health(health_place)  # al final: la página ya está dibujada si la API tarda
else:
    show_question(pending)
    with st.chat_message('assistant'), st.spinner(WAITING):
        answer = client.ask(pending)
        # Se guarda antes de volver a llamar a Streamlit, que aquí puede cortar la ejecución.
        st.session_state.history.append((pending, answer))
        st.session_state.pending = None
    st.rerun()
