"""Pruebas de los nodos `retrieve_text` y `query_sql` sin Chroma ni modelo."""

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from financial_analyst_agent.agent.errors import DATABASE_DOWN, SQL_FAILED, SQL_UNSAFE, failure
from financial_analyst_agent.agent.tools import query_sql, retrieve_text

DOC = Document(
    page_content='Climate change could disrupt our businesses.',
    metadata={
        'company': 'Goldman Sachs',
        'fiscal_year': 2024,
        'section': 'risk_factors',
        'section_title': 'Risk Factors',
        'heading': 'Climate',
        'source_file': 'data/raw/10k/GS.htm',
    },
)


def test_retrieve_text_keeps_company_year_section_and_file():
    update = retrieve_text({'question': 'q'}, retriever=RunnableLambda(lambda q: [DOC] * 7))
    assert len(update['sources']) == 5
    source = update['sources'][0]
    assert (source['company'], source['fiscal_year'], source['section'], source['source_file']) == (
        'Goldman Sachs',
        2024,
        'Risk Factors > Climate',
        'data/raw/10k/GS.htm',
    )
    assert source['label'] == 'Goldman Sachs | FY2024 | Risk Factors > Climate'
    assert 'error' not in update and 'answer' not in update


def test_retrieve_text_raises_so_the_graph_can_retry():
    def boom(question):
        raise RuntimeError('chroma down')

    with pytest.raises(RuntimeError):
        retrieve_text({'question': 'q'}, retriever=RunnableLambda(boom))


def test_query_sql_exposes_sql_rows_and_error():
    ok = {'sql': 'SELECT 1', 'columns': ['x'], 'rows': [{'x': 1}], 'error': None, 'attempts': 1}
    assert query_sql({'question': 'q'}, tool=lambda q: ok) == {
        'sql': 'SELECT 1',
        'rows': [{'x': 1}],
        'sql_attempts': 1,
    }

    bad = {
        'sql': 'DROP TABLE financials',
        'columns': [],
        'rows': [],
        'error': 'UnsafeSQLError: no',
        'attempts': 1,
    }
    update = query_sql({'question': 'q'}, tool=lambda q: bad)
    assert update['rows'] == [] and update['sql'] == 'DROP TABLE financials'
    assert update['error'] == [failure('query_sql', SQL_UNSAFE)]


@pytest.mark.parametrize(
    'error, reason',
    [
        ('La consulta falló tras 3 intentos. Último error: BinderException: no column', SQL_FAILED),
        (
            'La consulta falló tras 3 intentos. Último error: IOException: /home/x/finance.duckdb',
            DATABASE_DOWN,
        ),
    ],
)
def test_query_sql_hides_the_original_message(error, reason, caplog):
    bad = {'sql': 'x', 'columns': [], 'rows': [], 'error': error, 'attempts': 3}
    update = query_sql({'question': 'q'}, tool=lambda q: bad)
    assert update['error'] == [failure('query_sql', reason)]
    assert update['sql_attempts'] == 3
    assert error in caplog.text
