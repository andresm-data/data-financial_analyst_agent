# API del Financial Analyst Agent (FastAPI + uvicorn), sin datos ni modelos dentro.
#
# - Python 3.14: pyproject.toml exige >=3.14.
# - Dependencias de producción desde pyproject.toml + poetry.lock (sin el grupo dev),
#   instaladas por Poetry fijado en la etapa `deps`, sin entorno virtual. Poetry no
#   pasa a la imagen final.
# - data/, .env y los modelos NO entran: data/ se monta en ejecución, la caché de
#   Hugging Face (bge-small, reranker) vive en un volumen y los modelos de chat en
#   el contenedor de Ollama. Las variables de entorno se pasan al ejecutar.
# - Se ejecuta como el usuario `app` (UID 1000, sin privilegios), el mismo UID que
#   suele tener el dueño de data/ en el anfitrión.

# =============================================================================
FROM python:3.14.10-slim AS deps

# Compilador solo en esta etapa: scikit-network (dependencia de ragas) no tiene
# wheel para Python 3.14 y se compila desde el código fuente.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Poetry en su propio entorno: ni él ni sus dependencias llegan a /usr/local.
RUN python -m venv /opt/poetry \
    && /opt/poetry/bin/pip install --no-cache-dir poetry==2.4.1 \
    && /opt/poetry/bin/poetry --version

WORKDIR /build
COPY pyproject.toml poetry.lock ./

# Sin entorno virtual: instala en el Python del sistema (/usr/local), que es lo
# que se copia a la imagen final. Versiones exactas del lock; sin el grupo dev.
RUN POETRY_VIRTUALENVS_CREATE=false POETRY_NO_INTERACTION=1 \
    /opt/poetry/bin/poetry install --only main --no-root --no-cache \
    && find /usr/local -name '__pycache__' -prune -exec rm -rf {} +

# =============================================================================
FROM python:3.14.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app/.cache

COPY --from=deps /usr/local/lib/python3.14/site-packages /usr/local/lib/python3.14/site-packages
COPY --from=deps /usr/local/bin /usr/local/bin

WORKDIR /app
# El código va al final para no invalidar la capa de dependencias.
# Solo src/ y docs/schema.md: el resto del repo no hace falta en ejecución.
COPY --chown=root:root src/ /app/src/
# Esquema de la tabla `financials` que el prompt de SQL lee al ejecutarse.
COPY --chown=root:root docs/schema.md /app/docs/schema.md

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

CMD ["uvicorn", "financial_analyst_agent.api:app", "--app-dir", "/app/src", "--host", "0.0.0.0", "--port", "8000"]
