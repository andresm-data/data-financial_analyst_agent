"""Nodos de herramientas del agente: `retrieve_text` (RAG) y `query_sql` (SQL).

Cada nodo lee `state["question"]` y devuelve una actualización parcial del
estado. Reutilizan el código existente sin cambiarlo:

- `retrieve_text` usa el retriever por defecto de la cadena RAG
  (`rag.chain.default_retriever`: búsqueda híbrida + rerank, k=5) y solo
  recupera; no genera respuesta. La respuesta la escribe el nodo `answer`.
- `query_sql` usa `sql.tool.answer_with_sql` (validador, solo lectura y
  reintentos) y guarda por separado el SQL ejecutado, las filas, el número de
  intentos (`sql_attempts`, solo para medir) y el error.

- Antes de todo eso, `query_sql` pide la aprobación humana si está activada
  (`approval.sql_approved`). Sin aprobación no se llama a la herramienta.

Los nodos no capturan excepciones: el grafo reintenta una vez los fallos
transitorios y `errors.guard` guarda el error final en el estado. Los errores
de SQL no son excepciones: la herramienta los devuelve tras sus reintentos.

Uso rápido:
    poetry run python -m financial_analyst_agent.agent.tools text "pregunta"
    poetry run python -m financial_analyst_agent.agent.tools sql "pregunta"
"""

import json
import logging
import sys
from functools import cache

from langchain_core.documents import Document
from langchain_core.runnables import Runnable

from financial_analyst_agent.agent.approval import sql_approved
from financial_analyst_agent.agent.errors import (
    NOT_APPROVED,
    EmptyIndexError,
    failure,
    failure_from_sql,
)
from financial_analyst_agent.agent.state import AgentState, Source
from financial_analyst_agent.rag.chain import default_retriever
from financial_analyst_agent.rag.prompt import source_label
from financial_analyst_agent.rag.retrieval import K
from financial_analyst_agent.rag.vectorstore import get_vectorstore
from financial_analyst_agent.sql.tool import answer_with_sql

logger = logging.getLogger(__name__)


# =============================================================================
@cache
def text_retriever() -> Runnable:
    """Retriever de la cadena RAG (k=5), creado una vez: carga Chroma y el reranker.

    Si falta la carpeta del índice, `get_vectorstore` la crea vacía y sin
    avisar. Por eso se cuenta la colección entera: una búsqueda sin resultados
    no basta, porque también ocurre si el año no está indexado. El error no
    queda en la caché: tras crear el índice, la siguiente pregunta funciona.
    """
    store = get_vectorstore()
    if store._collection.count() == 0:
        raise EmptyIndexError('The Chroma collection is empty; run `index_chunks`')
    return default_retriever(store)


def to_source(doc: Document) -> Source:
    """Empresa, año, sección y archivo de origen de un chunk, con su texto."""
    meta = doc.metadata
    section = meta.get('section_title') or meta.get('section')
    if meta.get('heading'):
        section = f'{section} > {meta["heading"]}'
    return Source(
        company=meta.get('company'),
        fiscal_year=meta.get('fiscal_year'),
        section=section,
        source_file=meta.get('source_file'),
        label=source_label(doc),
        text=doc.page_content,
    )


# =============================================================================
def retrieve_text(state: AgentState, retriever: Runnable | None = None) -> AgentState:
    """Nodo: recupera los 5 chunks más relevantes y los guarda en `sources`."""
    docs = (retriever or text_retriever()).invoke(state['question'])[:K]
    return {'sources': [to_source(doc) for doc in docs]}


def query_sql(state: AgentState, tool=None) -> AgentState:
    """Nodo: genera y ejecuta el SQL; guarda `sql`, `rows` y, si falló, `error`.

    La aprobación va primero: al reanudar, el nodo se repite desde el principio.
    """
    if not sql_approved(state):
        logger.info('SQL query not approved, so it was not run')
        return {'error': [failure('query_sql', NOT_APPROVED)]}

    result = (tool or answer_with_sql)(state['question'])
    update: AgentState = {
        'sql': result['sql'],
        'rows': result['rows'],
        'sql_attempts': result.get('attempts'),
    }
    if result['error']:
        logger.error(
            'SQL tool failed after %s attempts: error=%s sql=%r',
            result.get('attempts'),
            result['error'],
            result['sql'],
        )
        update['error'] = [failure_from_sql(result['error'])]
    return update


# =============================================================================
def main() -> None:
    kind, question = sys.argv[1], ' '.join(sys.argv[2:])
    node = retrieve_text if kind == 'text' else query_sql
    update = node({'question': question})
    for source in update.get('sources', []):
        source['text'] = source['text'][:120] + '...'
    print(json.dumps(update, indent=2, default=str, ensure_ascii=False))


if __name__ == '__main__':
    main()
