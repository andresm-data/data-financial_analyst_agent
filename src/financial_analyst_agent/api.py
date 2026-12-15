"""API HTTP del agente con FastAPI: `POST /ask` y `GET /health`.

Arranque (solo en 127.0.0.1, puerto 8000):
    poetry run uvicorn financial_analyst_agent.api:app --reload
    poetry run python -m financial_analyst_agent.api

Decisiones (ver docs/api.md):

- El grafo se compila una sola vez al arrancar (`lifespan`) y queda en
  `app.state.graph`. `build_graph()` lleva `@cache`, así que `run_agent` usa
  ese mismo grafo. También se precargan Chroma, los embeddings y el reranker.
- La aprobación humana del SQL va siempre apagada (`require_sql_approval=False`):
  la API no tiene un flujo para reanudar una ejecución en pausa.
- Los endpoints son `def` (síncronos): FastAPI los ejecuta en su pool de hilos y
  el servidor sigue atendiendo `/health` mientras el modelo responde. DuckDB es
  seguro entre hilos aquí: la herramienta SQL abre una conexión de solo lectura
  por consulta (`sql/tool.run_sql`).
- `run_agent` nunca lanza: los fallos esperados (herramienta caída, consejo de
  inversión, límite de pasos) llegan como una respuesta normal con el mensaje.
  Cualquier otra excepción da un 500 con un mensaje genérico; el detalle va al log.
- Cada `answer` de `POST /ask` (también el rechazo fijo y los fallos esperados)
  lleva al final el aviso de `disclaimer.py`, una sola vez. Se añade aquí y no
  en el grafo para no cambiar las respuestas que mide la evaluación. Los
  errores HTTP (422, 500, 503, 504) no son respuestas del agente y no lo llevan.
- Proyecto local: sin autenticación ni CORS.
"""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from financial_analyst_agent.agent.graph import build_graph
from financial_analyst_agent.agent.run import NEEDS_APPROVAL, run_agent
from financial_analyst_agent.agent.tools import text_retriever
from financial_analyst_agent.api_models import AskRequest, AskResponse, HealthResponse
from financial_analyst_agent.disclaimer import with_disclaimer
from financial_analyst_agent.llm import get_llm, profile_settings
from financial_analyst_agent.observability import flush
from financial_analyst_agent.sql.db import DB_PATH

logger = logging.getLogger(__name__)

API_VERSION = '0.21.0'
HOST = '127.0.0.1'
PORT = 8000

INTERNAL_ERROR = 'The server could not answer this question because of an internal error.'
NOT_READY = 'The agent is not loaded yet. Check GET /health and the server log.'

MISSING_GRAPH = 'agent graph: not loaded (see the server log)'
MISSING_TEXT_INDEX = (
    '10-K search index: data/chroma is empty or could not be loaded '
    '(run `poetry run chunks` and `poetry run index_chunks`, then restart)'
)
MISSING_DATABASE = 'figures database: data/processed/finance.duckdb not found (run `make data`)'

DESCRIPTION = """
Answers questions about the 10-K annual reports of six US banks and their yearly figures.
Text questions use the 10-K excerpts (Chroma); figure questions run read-only SQL on DuckDB.

* Local only: listens on 127.0.0.1, with no authentication and no CORS.
* Human approval of SQL is always off in the API.
* The agent does not give investment advice: those questions get a fixed refusal.
"""


# =============================================================================
def configure_logging() -> None:
    """Muestra los INFO del paquete en la consola de uvicorn (que solo configura los suyos)."""
    package = logging.getLogger('financial_analyst_agent')
    if not package.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(levelname)s:     %(name)s: %(message)s'))
        package.addHandler(handler)
        package.setLevel(logging.INFO)


def load_text_index() -> bool:
    """Precarga Chroma, embeddings y reranker. Si falla, la API arranca igual.

    Las preguntas de texto responderán con el error del nodo `retrieve_text`.
    """
    try:
        text_retriever()
        return True
    except Exception:
        logger.exception('Could not preload the 10-K search index')
        return False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    started = time.perf_counter()
    app.state.graph = None
    app.state.text_index_loaded = False
    app.state.startup_seconds = None
    try:
        app.state.profile = profile_settings()
        get_llm()  # valida el perfil y crea el cliente del modelo
        app.state.graph = build_graph()
    except Exception:
        logger.exception('Could not load the agent graph; /ask will answer 503')
    app.state.text_index_loaded = load_text_index()
    app.state.startup_seconds = round(time.perf_counter() - started, 2)
    logger.info(
        'Startup finished in %.2f s: graph_loaded=%s text_index_loaded=%s',
        app.state.startup_seconds,
        app.state.graph is not None,
        app.state.text_index_loaded,
    )
    yield
    flush()  # envía las trazas pendientes de Langfuse (no hace nada sin tracing)
    logger.info('Shutdown finished')


app = FastAPI(
    title='Financial Analyst Agent API',
    description=DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Última barrera: nunca se envían trazas ni rutas internas al cliente."""
    logger.error('Unexpected error on %s %s', request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={'detail': INTERNAL_ERROR})


def graph_loaded(request: Request) -> bool:
    return getattr(request.app.state, 'graph', None) is not None


def missing_parts(graph: bool, text_index: bool, database: bool) -> list[str]:
    """Lo que falta para responder todo, en palabras claras (sin rutas absolutas)."""
    checks = [
        (graph, MISSING_GRAPH),
        (text_index, MISSING_TEXT_INDEX),
        (database, MISSING_DATABASE),
    ]
    return [message for ok, message in checks if not ok]


# =============================================================================
@app.post(
    '/ask',
    response_model=AskResponse,
    responses={
        500: {'description': 'Unexpected error (details only in the server log)'},
        503: {'description': 'The agent graph is not loaded'},
    },
)
def ask(body: AskRequest, request: Request) -> AskResponse:
    """Responde una pregunta con el agente (sin aprobación humana del SQL)."""
    if not graph_loaded(request):
        raise HTTPException(status_code=503, detail=NOT_READY)
    started = time.perf_counter()
    try:
        state = run_agent(body.question, require_sql_approval=False)
        if state.get('status') == NEEDS_APPROVAL:  # no debería pasar con la aprobación apagada
            raise RuntimeError('The agent paused for approval, which the API cannot resume')
        latency_ms = round((time.perf_counter() - started) * 1000)
        response = AskResponse.from_agent_state(state, latency_ms)
        response.answer = with_disclaimer(response.answer)
    except Exception:
        logger.exception('Unexpected error while answering /ask')
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from None
    logger.info(
        '/ask route=%s sources=%d sql=%s latency_ms=%d',
        response.route,
        len(response.sources),
        response.sql is not None,
        response.latency_ms,
    )
    return response


@app.get(
    '/health',
    response_model=HealthResponse,
    responses={
        503: {'model': HealthResponse, 'description': 'The agent graph is not loaded'},
    },
)
def health(request: Request, response: Response) -> HealthResponse:
    """Estado del servidor, sin llamar al modelo. 503 si el grafo no está cargado."""
    loaded = graph_loaded(request)
    if not loaded:
        response.status_code = 503
    profile = getattr(request.app.state, 'profile', None) or {}
    text_index = getattr(request.app.state, 'text_index_loaded', False)
    database = DB_PATH.exists()  # se mira en cada llamada: la base puede crearse después
    return HealthResponse(
        status='ok' if loaded else 'unavailable',
        graph_loaded=loaded,
        text_index_loaded=text_index,
        database_found=database,
        missing=missing_parts(loaded, text_index, database),
        profile=profile.get('name'),
        provider=profile.get('provider'),
        model=profile.get('model'),
        require_sql_approval=False,
        startup_seconds=getattr(request.app.state, 'startup_seconds', None),
    )


# =============================================================================
def main() -> None:
    import uvicorn

    uvicorn.run('financial_analyst_agent.api:app', host=HOST, port=PORT)


if __name__ == '__main__':
    main()
