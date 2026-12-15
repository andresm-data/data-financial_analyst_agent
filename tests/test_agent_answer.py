"""Pruebas del nodo `answer` con un modelo falso."""

import pytest
from langchain_core.messages import AIMessage

from financial_analyst_agent.agent import answer as a
from financial_analyst_agent.agent.errors import (
    SQL_FAILED,
    failure,
    failure_answer,
    incomplete_note,
)
from financial_analyst_agent.rag.prompt import NO_ANSWER, SYSTEM_RULES

SOURCE = {
    'company': 'Citigroup',
    'fiscal_year': 2024,
    'section': 'Risk Factors',
    'source_file': 'f.htm',
    'label': 'Citigroup | FY2024 | Risk Factors',
    'text': 'Rates may fall.',
}

SQL_ERROR = failure('query_sql', SQL_FAILED)
# Nombra un banco de los datos: sin la nota de cobertura.
COVERED_QUESTION = 'Which risks does Citigroup describe?'
numbers = a.numbers


class FakeLLM:
    def __init__(self, reply='ok'):
        self.reply, self.calls = reply, []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(
            self.reply,
            usage_metadata={'input_tokens': 100, 'output_tokens': 5, 'total_tokens': 105},
        )


def test_prompt_reuses_rag_rules_unchanged():
    assert a.ANSWER_RULES.startswith(SYSTEM_RULES)
    assert 'US dollars' in a.ANSWER_RULES and '(financials table)' in a.ANSWER_RULES
    assert 'report the value from the SQL result' in a.ANSWER_RULES
    assert 'Never recommend buying, selling or holding' in a.ANSWER_RULES


def test_no_context_does_not_call_model():
    llm = FakeLLM()
    q = COVERED_QUESTION
    assert a.answer({'question': q, 'sources': [], 'rows': []}, llm=llm)['answer'] == a.NO_CONTEXT
    assert a.answer({'question': q, 'sql': 'SELECT 1', 'rows': []}, llm=llm)['answer'] == a.NO_ROWS
    failed = a.answer({'question': 'q', 'rows': [], 'error': [SQL_ERROR]}, llm=llm)['answer']
    assert failed == failure_answer([SQL_ERROR])
    assert llm.calls == []


def test_one_call_with_text_and_rows():
    llm = FakeLLM('Net income was USD 1.5 billion (Citigroup, FY2024, Risk Factors).')
    state = {
        'question': 'q',
        'sources': [SOURCE],
        'sql': 'SELECT x',
        'rows': [{'net_income_usd_bn': 1.5}],
    }
    assert a.answer(state, llm=llm)['answer'].startswith('Net income')
    assert len(llm.calls) == 1
    human = llm.calls[0][1].content
    assert (
        '[1] Citigroup | FY2024 | Risk Factors' in human and '{"net_income_usd_bn": 1.5}' in human
    )
    assert 'SQL: SELECT x' in human


def test_sql_error_with_text_adds_note():
    state = {'question': COVERED_QUESTION, 'sources': [SOURCE], 'rows': [], 'error': [SQL_ERROR]}
    assert a.answer(state, llm=FakeLLM())['answer'].endswith(f'\n\n{incomplete_note([SQL_ERROR])}')
    # La nota también va si el modelo no supo responder.
    assert (
        a.answer(state, llm=FakeLLM(NO_ANSWER))['answer']
        == f'{NO_ANSWER}\n\n{incomplete_note([SQL_ERROR])}'
    )


@pytest.mark.parametrize(
    'reply, kept',
    [
        ('Rates may fall (Citigroup | FY2024 | Risk Factors).', True),
        ('In 2024, rates may fall.', True),
        ('Net income was USD 12.7 billion.', False),  # cifra fuera del contexto
        ('The figure you gave, 99, is right.', False),  # solo está en la pregunta
        ('Rates may fall (financials table).', False),  # no hubo filas
        ('Rates may fall (Citigroup | FY2024 | Risk Factors > Made Up).', False),
        ('Rates may fall (Goldman Sachs | FY2024 | Risk Factors).', False),
    ],
)
def test_partial_answer_never_shows_unsupported_figures_or_citations(reply, kept):
    state = {'question': 'Was it 99?', 'sources': [SOURCE], 'error': [SQL_ERROR]}
    out = a.answer(state, llm=FakeLLM(reply))['answer']
    assert (reply in out) is kept
    assert out.startswith(reply if kept else NO_ANSWER) and out.endswith(
        incomplete_note([SQL_ERROR])
    )


def test_no_answer_is_normalized():
    state = {'question': COVERED_QUESTION, 'sources': [SOURCE]}
    out = a.answer(state, llm=FakeLLM('The context does not say.'))
    assert out['answer'] == NO_ANSWER


def test_sources_block_is_added_from_state():
    state = {'question': 'q', 'sources': [SOURCE, SOURCE], 'sql': 'SELECT x', 'rows': [{'x': 1}]}
    out = a.answer(state, llm=FakeLLM('Some answer.'))['answer']
    assert out.endswith(
        'Sources:\n  - Citigroup | FY2024 | Risk Factors\n'
        '  - financials table (SQL query above; amounts in US dollars)'
    )
    assert (
        'Sources:'
        not in a.answer({'question': 'q', 'sources': [SOURCE]}, llm=FakeLLM(NO_ANSWER))['answer']
    )


def test_rows_are_capped_in_prompt_and_answer_says_so():
    rows = [{'company': f'B{i}', 'value_usd_bn': i} for i in range(a.MAX_PROMPT_ROWS + 5)]
    llm = FakeLLM('Some answer.')
    out = a.answer({'question': 'q', 'sql': 'SELECT x', 'rows': rows}, llm=llm)['answer']
    human = llm.calls[0][1].content
    assert f'"company": "B{a.MAX_PROMPT_ROWS - 1}"' in human
    assert f'"company": "B{a.MAX_PROMPT_ROWS}"' not in human
    assert f'only the first {a.MAX_PROMPT_ROWS} of {len(rows)} rows' in human
    assert out.endswith(f'first {a.MAX_PROMPT_ROWS} of {len(rows)} rows returned by the SQL query.')


def test_no_truncation_note_for_few_rows():
    out = a.answer({'question': 'q', 'sql': 'SELECT x', 'rows': [{'x': 1}]}, llm=FakeLLM('ok'))[
        'answer'
    ]
    assert 'Note:' not in out


def test_table_figure_is_added_when_text_and_rows():
    state = {
        'question': 'q',
        'sources': [SOURCE],
        'sql': 'SELECT x',
        'rows': [{'net_income_usd_bn': 58.471}],
    }
    out = a.answer(state, llm=FakeLLM('Net income was $58.5 billion.'))['answer']
    assert '  - net_income_usd_bn = 58.471' in out
    assert out.index('Figures from the financials table') < out.index('Sources:')
    only_rows = a.answer(
        {'question': 'q', 'sql': 'SELECT x', 'rows': [{'x': 1}]}, llm=FakeLLM('ok')
    )['answer']
    assert 'Figures from the financials table' not in only_rows


def test_table_figures_caps_rows():
    text = a.table_figures([{'x': i} for i in range(8)])
    assert '  - x = 4' in text and '  - x = 5' not in text and '... and 3 more rows' in text


# =============================================================================
# Nota de cobertura: la pregunta no nombra ninguno de los bancos de los datos
OTHER_BANK = 'How much net income did a regional lender in Ohio report for 2021?'


@pytest.mark.parametrize(
    'state, base',
    [
        ({'sql': 'SELECT 1', 'rows': []}, a.NO_ROWS),
        ({'sources': [], 'rows': []}, a.NO_CONTEXT),
    ],
    ids=['no_rows', 'no_context'],
)
def test_no_data_for_an_uncovered_bank_says_which_banks_are_covered(state, base):
    llm = FakeLLM()
    out = a.answer({'question': OTHER_BANK, **state}, llm=llm)['answer']
    _, note = a.covered_banks()
    assert out == f'{base}\n\n{note}'
    assert 'not in the data' in note
    for name in [
        'JPMorgan Chase',
        'Bank of America',
        'Citigroup',
        'Goldman Sachs',
        'Morgan Stanley',
    ]:
        assert name in note
    assert not numbers(out) - numbers(note)  # ninguna cifra inventada
    assert llm.calls == []


def test_a_model_no_answer_for_an_uncovered_bank_gets_the_note():
    out = a.answer({'question': OTHER_BANK, 'sources': [SOURCE]}, llm=FakeLLM(NO_ANSWER))
    assert out['answer'] == f'{NO_ANSWER}\n\n{a.covered_banks()[1]}'


@pytest.mark.parametrize('alias', ['Citi', 'Goldman', 'BofA', 'JPMorgan', 'TFC', 'Morgan Stanley'])
def test_a_covered_bank_by_name_or_alias_gets_no_note(alias):
    state = {
        'question': f'How much net income did {alias} report for 2021?',
        'sql': 'S',
        'rows': [],
    }
    assert a.answer(state, llm=FakeLLM())['answer'] == a.NO_ROWS


def test_tool_failures_keep_their_own_message_without_the_note():
    state = {'question': OTHER_BANK, 'rows': [], 'error': [SQL_ERROR]}
    assert a.answer(state, llm=FakeLLM())['answer'] == failure_answer([SQL_ERROR])


def test_a_real_answer_for_a_general_question_gets_no_note():
    out = a.answer({'question': OTHER_BANK, 'sources': [SOURCE]}, llm=FakeLLM('Rates may fall.'))
    assert a.covered_banks()[1] not in out['answer']
