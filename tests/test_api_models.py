"""Pruebas de los modelos Pydantic de la API (sin servidor ni modelo de lenguaje)."""

import csv
import difflib
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from financial_analyst_agent.api_models import (
    EXAMPLE_QUESTIONS,
    MAX_QUESTION_CHARS,
    AskRequest,
    AskResponse,
    Source,
)

QUESTIONS_CSV = Path(__file__).resolve().parents[1] / 'eval' / 'questions.csv'
MAX_SIMILARITY = 0.8


def normalize(text: str) -> str:
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', text.lower()).split())


def eval_questions() -> list[str]:
    with QUESTIONS_CSV.open(encoding='utf-8') as f:
        return [row['question'] for row in csv.DictReader(f)]


# =============================================================================
# AskRequest
def test_strips_spaces_from_the_question():
    assert (
        AskRequest(question='  What were Citigroup deposits in 2019?\n').question
        == 'What were Citigroup deposits in 2019?'
    )


def test_accepts_a_question_at_the_maximum_length():
    assert len(AskRequest(question='a' * MAX_QUESTION_CHARS).question) == MAX_QUESTION_CHARS


@pytest.mark.parametrize(
    'value, error_type',
    [
        ('', 'string_too_short'),
        ('   \n\t ', 'string_too_short'),
        ('a' * (MAX_QUESTION_CHARS + 1), 'string_too_long'),
        (123, 'string_type'),
        (None, 'string_type'),
        (['What?'], 'string_type'),
    ],
)
def test_rejects_invalid_questions(value, error_type):
    with pytest.raises(ValidationError) as info:
        AskRequest(question=value)
    assert info.value.errors()[0]['type'] == error_type


def test_spaces_do_not_count_towards_the_maximum_length():
    padded = ' ' * 50 + 'a' * MAX_QUESTION_CHARS + ' ' * 50
    assert len(AskRequest(question=padded).question) == MAX_QUESTION_CHARS


def test_requires_the_question_and_rejects_extra_fields():
    with pytest.raises(ValidationError):
        AskRequest()
    with pytest.raises(ValidationError):
        AskRequest(question='What?', require_sql_approval=True)


# =============================================================================
# AskResponse
STATE = {
    'question': 'q',
    'route': 'text',
    'answer': 'Some answer.',
    'sql': None,
    'error': [],
    'sources': [
        {
            'company': 'Citigroup',
            'fiscal_year': 2024,
            'section': 'Risk Factors',
            'source_file': 'f.txt',
            'label': 'Citigroup | FY2024 | Risk Factors',
            'text': 'long',
        }
    ],
}


def test_builds_the_response_from_the_agent_state():
    response = AskResponse.from_agent_state(STATE, latency_ms=1234)
    assert response.route == 'text'
    assert response.sources == [
        Source(company='Citigroup', year=2024, section='Risk Factors', source_file='f.txt')
    ]
    assert response.sql is None and response.latency_ms == 1234
    assert 'text' not in response.sources[0].model_dump()  # el texto del chunk no se envía


def test_state_without_route_sources_or_sql_is_valid():
    """Si falla el clasificador, el estado solo trae la respuesta."""
    response = AskResponse.from_agent_state({'answer': 'I could not answer.'}, latency_ms=5)
    assert response.route is None and response.sources == [] and response.sql is None


def test_rejects_an_unknown_route_and_a_negative_latency():
    with pytest.raises(ValidationError):
        AskResponse(answer='a', route='sql', latency_ms=1)
    with pytest.raises(ValidationError):
        AskResponse(answer='a', latency_ms=-1)


def test_source_file_is_optional_and_year_must_be_a_number():
    assert Source(company='JPM', year=2025, section='MD&A').source_file is None
    with pytest.raises(ValidationError):
        Source(company='JPM', year='last year', section='MD&A')


# =============================================================================
# Ejemplos del esquema OpenAPI
def test_openapi_examples_are_valid():
    for example in AskRequest.model_json_schema()['examples']:
        AskRequest(**example)
    for example in AskResponse.model_json_schema()['examples']:
        AskResponse(**example)


@pytest.mark.parametrize('kind', EXAMPLE_QUESTIONS)
def test_example_questions_are_not_eval_questions(kind):
    example = normalize(EXAMPLE_QUESTIONS[kind])
    for question in eval_questions():
        ratio = difflib.SequenceMatcher(None, example, normalize(question)).ratio()
        assert example != normalize(question)
        assert ratio <= MAX_SIMILARITY, f'{kind}: {ratio:.2f} similar to {question!r}'
