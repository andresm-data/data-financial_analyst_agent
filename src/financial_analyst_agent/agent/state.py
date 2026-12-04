"""Estado compartido del grafo del agente (diseño: docs/agent_graph.md).

`total=False`: cada nodo devuelve solo los campos que escribe, y LangGraph los
une al estado. Los campos son los de la tabla "Planned state" del diseño.
"""
import operator
from typing import Annotated, Any, TypedDict


class Source(TypedDict):
    """Un fragmento del 10-K recuperado por `retrieve_text`."""

    company: str
    fiscal_year: int
    section: str        # sección, con el apartado si lo hay ("MD&A > NET INTEREST INCOME")
    source_file: str    # archivo de la sección de origen (data/processed/sections/...)
    label: str          # "Empresa | FYaaaa | Sección", como en la cadena RAG
    text: str


class NodeFailure(TypedDict):
    """Fallo de un nodo, con textos fijos que se pueden mostrar al usuario."""

    node: str
    cause: str          # qué falló
    hint: str           # qué puede hacer el usuario


class AgentState(TypedDict, total=False):
    question: str
    require_sql_approval: bool  # lo fija `run_agent`; se guarda para poder reanudar
    route: str
    route_reason: str
    sources: list[Source]
    sql: str | None
    # Intentos de SQL de `answer_with_sql` (1 a 3, contando las correcciones).
    # Solo informativo: lo lee eval/run_benchmark.py; ningún nodo lo usa.
    sql_attempts: int
    rows: list[dict[str, Any]]
    answer: str
    # Lista con reductor: LangGraph suma los fallos de cada nodo y no se pierde ninguno.
    error: Annotated[list[NodeFailure], operator.add]
