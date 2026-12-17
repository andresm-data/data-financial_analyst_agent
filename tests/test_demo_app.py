"""Prueba de humo de la página del demo con `AppTest`: sin API, red ni navegador.

Se salta si no está instalado el grupo `demo` (Streamlit).
"""

from pathlib import Path

import pytest

pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest  # noqa: E402

from financial_analyst_agent.api_models import MAX_QUESTION_CHARS, AskResponse  # noqa: E402
from financial_analyst_agent.demo import client  # noqa: E402
from financial_analyst_agent.demo.examples import EXAMPLES  # noqa: E402
from financial_analyst_agent.disclaimer import with_disclaimer  # noqa: E402

APP = Path(__file__).resolve().parents[1] / 'demo' / 'app.py'

TEXT = AskResponse(
    answer=with_disclaimer('Costs rose from $1.2 billion to $1.5 billion.'),
    route='both',
    sources=[
        {
            'company': 'Citigroup',
            'year': 2024,
            'section': 'Risk Factors > Other',
            'source_file': 'data/raw/10k/C_2025.htm',
        }
    ]
    * 2,
    sql='SELECT 1',
    latency_ms=61500,
)
REFUSAL = AskResponse(answer=with_disclaimer('I cannot.'), route='out_of_scope', latency_ms=900)
NO_ROUTE = AskResponse(answer=with_disclaimer('The classifier failed.'), latency_ms=900)


@pytest.fixture
def asked(monkeypatch):
    """Reemplaza el cliente: `asked.reply` es la respuesta y `asked` las preguntas enviadas."""

    class Asked(list):
        reply = client.AskResult(status='ok', response=TEXT)

    questions = Asked()

    def ask(question):
        questions.append(question)
        return questions.reply

    monkeypatch.setattr(client, 'ask', ask)
    monkeypatch.setattr(client, 'get_health', lambda: client.HealthResult(reachable=True))
    return questions


def open_page() -> AppTest:
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception
    return page


def markdown(page: AppTest) -> str:
    return '\n'.join(m.value for m in page.markdown)


# =============================================================================
def test_chat_shows_the_answer_with_disclaimer_and_details(asked):
    page = open_page()
    assert page.chat_input[0].proto.max_chars == MAX_QUESTION_CHARS

    page.chat_input[0].set_value('Why did costs rise?').run()

    assert not page.exception
    assert asked == ['Why did costs rise?']
    text = markdown(page)
    assert r'from \$1.2 billion to \$1.5 billion' in text
    assert text.count('This is not investment advice.') == 1
    assert '`both`' in text and '61.5 s' in text
    assert text.count('Citigroup, FY2024, Risk Factors > Other (C_2025.htm)') == 1
    assert [c.value for c in page.code] == ['SELECT 1']
    assert not page.chat_input[0].disabled


def test_history_keeps_the_details_of_earlier_answers(asked):
    page = open_page()
    page.chat_input[0].set_value('one').run()
    asked.reply = client.AskResult(status='ok', response=REFUSAL)
    page.chat_input[0].set_value('two').run()

    assert asked == ['one', 'two']  # nothing is sent twice
    assert [e.label for e in page.expander] == ['Details', 'Details']
    assert 'no 10-K excerpts' in markdown(page)
    assert len(page.code) == 1  # the refusal has no SQL


def test_example_buttons_send_their_question_once(asked):
    page = open_page()
    for route in EXAMPLES:
        page.button(key=f'example_{route}').click().run()
    assert asked == [question for _, question in EXAMPLES.values()]
    assert not page.button[0].disabled


def test_answer_without_route(asked):
    asked.reply = client.AskResult(status='ok', response=NO_ROUTE)
    page = open_page()
    page.chat_input[0].set_value('q').run()
    assert 'could not be classified' in markdown(page)


def test_api_error_is_shown_and_the_chat_still_works(asked):
    asked.reply = client.failure('timeout')
    page = open_page()
    page.chat_input[0].set_value('q').run()
    assert [e.value for e in page.error] == [client.MESSAGES['timeout']]
    assert not page.expander

    asked.reply = client.AskResult(status='ok', response=TEXT)
    page.chat_input[0].set_value('q2').run()
    assert len(page.expander) == 1


def test_health_problems_are_shown(asked, monkeypatch):
    health = client.HealthResult(reachable=False, problems=(client.MESSAGES['unreachable'],))
    monkeypatch.setattr(client, 'get_health', lambda: health)
    page = open_page()
    assert client.MESSAGES['unreachable'] in page.warning[0].value
