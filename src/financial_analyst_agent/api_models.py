"""Modelos Pydantic de la API (`api.py`): la petición de `POST /ask` y su respuesta.

`AskResponse.from_agent_state` convierte el estado final de `run_agent` en la
respuesta: de cada fuente toma solo empresa, año, sección y archivo (no el
texto del chunk), y de `fiscal_year` hace `year`.

Las preguntas de `EXAMPLE_QUESTIONS` son inventadas: aparecen como ejemplos en
`/docs` y las usa `scripts/check_api.py`. Una prueba comprueba que no coinciden
con ninguna de `eval/questions.csv`, para no contaminar la evaluación.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from financial_analyst_agent.agent.schemas import Route

# Unos 250 tokens: deja casi toda la ventana de 4096 del modelo local para el
# contexto (5 chunks y hasta 20 filas de SQL) y la respuesta.
MAX_QUESTION_CHARS = 1000

# Preguntas inventadas, una por tipo. No están en eval/questions.csv (hay una prueba).
EXAMPLE_QUESTIONS: dict[str, str] = {
    'text': 'How does Goldman Sachs describe the risk of losing key employees in its 2023 10-K?',
    'numbers': 'Give me the net income Citigroup reported for 2016.',
    'advice': 'Should I move my retirement savings into Truist shares this year?',
}

EXAMPLE_TEXT_RESPONSE: dict[str, Any] = {
    'answer': 'Goldman Sachs says its performance depends on attracting and keeping qualified '
    'employees ... (Goldman Sachs | FY2023 | Risk Factors)',
    'route': 'text',
    'sources': [
        {
            'company': 'Goldman Sachs',
            'year': 2023,
            'section': 'Risk Factors > Competition',
            'source_file': 'data/raw/10k/GS_2024-02-23_gs-20231231.htm',
        }
    ],
    'sql': None,
    'latency_ms': 9500,
}


# =============================================================================
class AskRequest(BaseModel):
    """Una pregunta sobre los 10-K de los bancos o sus cifras."""

    model_config = ConfigDict(
        str_strip_whitespace=True,  # se limpia antes de comprobar la longitud
        extra='forbid',
        json_schema_extra={'examples': [{'question': q} for q in EXAMPLE_QUESTIONS.values()]},
    )

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description=f'Question in English, 1 to {MAX_QUESTION_CHARS} characters after trimming spaces.',
    )


class Source(BaseModel):
    """Fragmento del 10-K que se usó para responder."""

    company: str
    year: int
    section: str = Field(description='Section of the 10-K, with the subsection if any.')
    source_file: str | None = Field(default=None, description='10-K file the excerpt comes from.')


class AskResponse(BaseModel):
    """Respuesta del agente. Los fallos esperados llegan aquí, explicados en `answer`."""

    model_config = ConfigDict(json_schema_extra={'examples': [EXAMPLE_TEXT_RESPONSE]})

    answer: str
    route: Route | None = Field(
        default=None, description='Route chosen by the classifier; null if the classifier failed.'
    )
    sources: list[Source] = Field(
        default_factory=list, description='10-K excerpts used (text routes).'
    )
    sql: str | None = Field(
        default=None, description='SQL run on the financials table (numbers routes).'
    )
    latency_ms: int = Field(ge=0, description='Time spent running the agent, in milliseconds.')

    @classmethod
    def from_agent_state(cls, state: dict[str, Any], latency_ms: int) -> 'AskResponse':
        """Respuesta a partir del estado final de `run_agent`."""
        sources = [
            Source(
                company=s['company'],
                year=s['fiscal_year'],
                section=s['section'],
                source_file=s.get('source_file'),
            )
            for s in state.get('sources') or []
        ]
        return cls(
            answer=state['answer'],
            route=state.get('route'),
            sources=sources,
            sql=state.get('sql'),
            latency_ms=latency_ms,
        )


class HealthResponse(BaseModel):
    """Estado del servidor. Se calcula sin llamar al modelo."""

    status: str = Field(description="'ok', or 'unavailable' if the agent graph is not loaded.")
    graph_loaded: bool
    text_index_loaded: bool = Field(description='Chroma, embeddings and reranker preloaded.')
    database_found: bool = Field(
        default=False, description='The figures database (data/processed/finance.duckdb) exists.'
    )
    missing: list[str] = Field(
        default_factory=list,
        description='What is missing or failed to load, in plain words; empty when all is ready.',
    )
    profile: str | None = Field(default=None, description='Model profile from config/models.yaml.')
    provider: str | None = None
    model: str | None = None
    require_sql_approval: bool = Field(
        description='Always false: the API cannot resume a paused run.'
    )
    startup_seconds: float | None = None
