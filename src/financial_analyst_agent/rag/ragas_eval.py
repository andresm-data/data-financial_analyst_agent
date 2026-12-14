"""Evalúa la cadena RAG con RAGAS: faithfulness y answer relevancy.

Usa las preguntas `type = text` de eval/questions.csv y el índice de Chroma
que indique config/rag.yaml, así que para comparar tamaños de chunk solo se
cambia la config. Todo corre en local con Ollama:

- Generador: la cadena RAG de siempre (`chain.get_chain`, con cita, búsqueda
  híbrida + rerank, k=5, llama3.2:3b).
- Juez: `JUDGE_MODEL` a temperatura `JUDGE_TEMPERATURE`, de otra familia que
  el generador para que no se califique a sí mismo.
- Embeddings de answer relevancy: bge-small, los mismos del índice.

Dos fases, para no tener los dos modelos en memoria a la vez y poder retomar:
1. La cadena responde cada pregunta; respuesta y contextos se guardan en
   data/eval/ (ignorada por git). Las ya respondidas no se repiten.
2. RAGAS califica todas las respuestas y escribe eval/results/chunk_<size>.csv
   con un puntaje por pregunta y la configuración en cada fila.

RAGAS califica "I do not know" con 0 en las dos métricas; la columna
`no_answer` lo marca para poder separar abstenciones de respuestas malas.

Uso: `poetry run ragas_eval`, `poetry run ragas_eval --limit 2` (prueba corta)
o `poetry run ragas_eval --ids 1,2,14` (subconjunto fijo, igual en cada tamaño).

`--judge MODELO` cambia el juez de Ollama (por defecto `JUDGE_MODEL`).

`--from-benchmark CSV --output SALIDA` puntúa, sin volver a ejecutar el
agente, las preguntas `type = text` de un CSV de eval/run_benchmark.py con sus
columnas `answer` y `contexts_json`. Guarda tras cada fila (se retoma solo),
reintenta una vez las métricas que dieron NaN y escribe `SALIDA.meta.json` con
el juez, la versión de ragas y, por métrica, las filas no puntuables (sin
fragmentos no hay fidelidad), los NaN que quedaron y dos medias: la de las
filas puntuadas (con su n) y la que cuenta como 0 las no puntuables.
"""

import argparse
import json
import math
import os
import time
from datetime import date
from pathlib import Path

# RAGAS manda estadísticas de uso a sus servidores si no se desactiva.
os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')

import pandas as pd  # noqa: E402
from langchain_core.runnables import Runnable  # noqa: E402

from financial_analyst_agent.embeddings import MODEL_NAME as EMBEDDINGS_MODEL  # noqa: E402
from financial_analyst_agent.ingest.download_10k import PROJECT_ROOT  # noqa: E402
from financial_analyst_agent.llm import model_name  # noqa: E402
from financial_analyst_agent.rag.chain import is_no_answer  # noqa: E402
from financial_analyst_agent.rag.chunking import load_chunking_config, load_index_paths  # noqa: E402
from financial_analyst_agent.rag.retrieval import K  # noqa: E402

# =============================================================================
QUESTIONS_FILE = PROJECT_ROOT / 'eval' / 'questions.csv'
RESULTS_DIR = PROJECT_ROOT / 'eval' / 'results'
ANSWERS_DIR = PROJECT_ROOT / 'data' / 'eval'

JUDGE_MODEL = 'qwen2.5:3b'
JUDGE_TEMPERATURE = 0.0
# Contexto del juez en tokens: cabe el prompt de faithfulness con 5 chunks de 1000.
JUDGE_NUM_CTX = 8192
# Segundos por llamada al juez; en CPU un prompt largo tarda más de un minuto.
JUDGE_TIMEOUT = 900

METRICS = ['faithfulness', 'answer_relevancy']
RESULT_COLUMNS = [
    'id',
    'question',
    'answer',
    'no_answer',
    'n_contexts',
    *METRICS,
    'error',
    'chunk_size',
    'chunk_overlap',
    'k',
    'chroma_dir',
    'generator_model',
    'judge_model',
    'judge_temperature',
    'embeddings_model',
    'run_date',
]


# =============================================================================
def load_text_questions(path: Path = QUESTIONS_FILE) -> pd.DataFrame:
    """Preguntas `type = text` de eval/questions.csv, en orden de `id`."""
    questions = pd.read_csv(path)
    return questions[questions['type'] == 'text'].sort_values('id').reset_index(drop=True)


def select_questions(
    questions: pd.DataFrame, ids: list[int] | None = None, limit: int | None = None
) -> pd.DataFrame:
    """Subconjunto para corridas más cortas: por `id` exactos o las primeras N.

    Un `id` que no está en `questions` es un error, para no comparar en
    silencio dos corridas con preguntas distintas.
    """
    if ids:
        missing = sorted(set(ids) - set(questions['id']))
        if missing:
            raise ValueError(f'ids que no son preguntas de texto: {missing}')
        questions = questions[questions['id'].isin(ids)].reset_index(drop=True)
    if limit:
        questions = questions.head(limit)
    return questions


# =============================================================================
def answer_question(chain: Runnable, question: str) -> dict:
    """Respuesta y contextos de una pregunta; si la cadena falla, el error."""
    try:
        result = chain.invoke(question)
    except Exception as exc:  # se registra y se sigue: no se descarta en silencio
        return {'answer': '', 'contexts': [], 'error': f'{type(exc).__name__}: {exc}'}

    return {
        'answer': result['answer'],
        'contexts': [doc.page_content for doc in result['context']],
        'error': '',
    }


def load_answers(path: Path) -> dict[int, dict]:
    """Respuestas ya guardadas por `answer_all`, por `id` de pregunta."""
    if not path.exists():
        return {}
    with path.open(encoding='utf-8') as f:
        return {row['id']: row for row in map(json.loads, f)}


def answer_all(chain_factory, questions: pd.DataFrame, path: Path) -> list[dict]:
    """Responde las preguntas que falten en `path` y devuelve todas en orden.

    Las que fallaron antes se vuelven a intentar. La cadena se crea solo si
    hay algo que responder.
    """
    saved = {id_: row for id_, row in load_answers(path).items() if not row['error']}
    pending = questions[~questions['id'].isin(saved)]
    if len(pending):
        chain = chain_factory()
        path.parent.mkdir(parents=True, exist_ok=True)
        for n, row in enumerate(pending.itertuples(), 1):
            start = time.perf_counter()
            saved[row.id] = {
                'id': int(row.id),
                'question': row.question,
                **answer_question(chain, row.question),
            }
            print(
                f'[{n}/{len(pending)}] id={row.id} {time.perf_counter() - start:.0f} s '
                f'{saved[row.id]["error"] or saved[row.id]["answer"][:80]!r}'
            )
            # Se reescribe el archivo entero para no dejar intentos fallidos repetidos.
            with path.open('w', encoding='utf-8') as f:
                for item in sorted(saved.values(), key=lambda r: r['id']):
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')

    return [saved[id_] for id_ in questions['id'] if id_ in saved]


# =============================================================================
def get_judge(model: str = JUDGE_MODEL):
    """Juez de RAGAS: `model` de Ollama (por defecto `JUDGE_MODEL`), en modo JSON.

    Modelo y embeddings se pasan siempre explícitos a `evaluate`: sin ellos,
    RAGAS usaría OpenAI por defecto.
    """
    from langchain_ollama import ChatOllama
    from ragas.llms import LangchainLLMWrapper

    from financial_analyst_agent.llm import DEFAULT_BASE_URL

    return LangchainLLMWrapper(
        ChatOllama(
            model=model,
            temperature=JUDGE_TEMPERATURE,
            num_ctx=JUDGE_NUM_CTX,
            format='json',
            base_url=os.getenv('OLLAMA_BASE_URL') or DEFAULT_BASE_URL,
        )
    )


def score(
    answers: list[dict], judge_model: str = JUDGE_MODEL, metrics: list[str] = METRICS
) -> pd.DataFrame:
    """Puntajes de `metrics` (por defecto las dos) de cada respuesta, en el mismo orden.

    Las preguntas que fallaron en la cadena no se mandan al juez y quedan con
    NaN; las que el juez no pudo calificar también quedan con NaN.
    """
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    from financial_analyst_agent.embeddings import get_embeddings

    scores = pd.DataFrame(math.nan, index=range(len(answers)), columns=METRICS)
    ok = [i for i, row in enumerate(answers) if not row['error']]
    if not ok or not metrics:
        return scores

    dataset = EvaluationDataset.from_list(
        [
            {
                'user_input': answers[i]['question'],
                'response': answers[i]['answer'],
                'retrieved_contexts': answers[i]['contexts'],
            }
            for i in ok
        ]
    )
    metric_classes = {'faithfulness': Faithfulness, 'answer_relevancy': ResponseRelevancy}
    result = evaluate(
        dataset,
        metrics=[metric_classes[m]() for m in metrics],
        llm=get_judge(judge_model),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        # Una llamada a la vez: en CPU, varias en paralelo solo se estorban.
        run_config=RunConfig(timeout=JUDGE_TIMEOUT, max_retries=3, max_workers=1),
    ).to_pandas()
    scores.loc[ok, metrics] = result[metrics].to_numpy()

    return scores


# =============================================================================
def build_results(
    answers: list[dict], scores: pd.DataFrame, run_date: str, judge_model: str = JUDGE_MODEL
) -> pd.DataFrame:
    """Una fila por pregunta con sus puntajes y la configuración del experimento."""
    config = load_chunking_config()
    results = pd.DataFrame(
        {
            'id': [row['id'] for row in answers],
            'question': [row['question'] for row in answers],
            'answer': [row['answer'] for row in answers],
            'no_answer': [not row['error'] and is_no_answer(row['answer']) for row in answers],
            'n_contexts': [len(row['contexts']) for row in answers],
            **{metric: scores[metric].to_numpy() for metric in METRICS},
            'error': [row['error'] for row in answers],
        }
    )
    results = results.assign(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        k=K,
        chroma_dir=load_index_paths().chroma_dir.relative_to(PROJECT_ROOT).as_posix(),
        generator_model=model_name(),
        judge_model=judge_model,
        judge_temperature=JUDGE_TEMPERATURE,
        embeddings_model=EMBEDDINGS_MODEL,
        run_date=run_date,
    )
    return results[RESULT_COLUMNS]


def summary(results: pd.DataFrame) -> str:
    """Promedio de cada métrica, cuántas preguntas tienen NaN y cuáles, y abstenciones."""
    lines = [f'I do not know: {int(results["no_answer"].sum())}/{len(results)}']
    for metric in METRICS:
        missing = results.loc[results[metric].isna(), 'id'].tolist()
        lines.append(
            f'{metric}: {results[metric].mean():.3f} '
            f'({results[metric].notna().sum()}/{len(results)} calificadas; NaN en id={missing})'
        )
    return '\n'.join(lines)


# =============================================================================
# Puntuar un CSV de eval/run_benchmark.py sin volver a ejecutar el agente.
BENCHMARK_COLUMNS = [
    'id',
    'question',
    'route',
    'answer',
    'no_answer',
    'n_contexts',
    *METRICS,
    'faithfulness_scorable',
    'answer_relevancy_scorable',
    'attempts',
    'generator_profile',
    'generator_model',
    'judge_model',
    'judge_temperature',
    'embeddings_model',
    'run_date',
]


def load_benchmark_answers(path: Path) -> list[dict]:
    """Filas `type = text` de un CSV del benchmark, con `answer` y `contexts_json` guardados."""
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = rows[rows['type'] == 'text'].assign(id=lambda d: d['id'].astype(int)).sort_values('id')
    return [
        {
            'id': int(r['id']),
            'question': r['question'],
            'route': r['route'],
            'answer': r['answer'],
            'contexts': json.loads(r['contexts_json'] or '[]'),
            'profile': r['profile'],
            'model': r['model'],
            'error': '',
        }
        for _, r in rows.iterrows()
    ]


def scorable_metrics(row: dict) -> list[str]:
    """Métricas que se pueden calcular en la fila.

    Sin respuesta no se puntúa nada. Sin fragmentos recuperados (p. ej. una
    pregunta de texto enviada a la ruta de cifras) no hay contra qué medir la
    fidelidad, pero la relevancia solo usa pregunta y respuesta.
    """
    if not row['answer'].strip():
        return []
    return [m for m in METRICS if m != 'faithfulness' or row['contexts']]


def score_benchmark(
    answers: list[dict], output: Path, judge_model: str, run_date: str, scorer=score
) -> pd.DataFrame:
    """Puntúa fila a fila, guarda tras cada una y reintenta una vez las que dieron NaN.

    Retoma: las filas ya guardadas en `output` no se repiten (las que tienen
    NaN tras un solo intento sí pasan al reintento). `attempts` vale 0 si la
    fila no era puntuable, 1 o 2.
    """
    saved = {}
    if output.exists():
        previous = pd.read_csv(output)
        saved = {int(r['id']): r.to_dict() for _, r in previous.iterrows()}

    def save() -> None:
        table = pd.DataFrame(
            [saved[a['id']] for a in answers if a['id'] in saved], columns=BENCHMARK_COLUMNS
        )
        tmp = output.with_name(output.name + '.tmp')
        table.to_csv(tmp, index=False)
        tmp.replace(output)

    def run(row: dict, metrics: list[str], attempt: int) -> None:
        start = time.perf_counter()
        scores = scorer([row], judge_model, metrics).iloc[0]
        entry = saved.get(row['id']) or {
            'id': row['id'],
            'question': row['question'],
            'route': row['route'],
            'answer': row['answer'],
            'no_answer': is_no_answer(row['answer']),
            'n_contexts': len(row['contexts']),
            **{m: math.nan for m in METRICS},
            'faithfulness_scorable': 'faithfulness' in scorable_metrics(row),
            'answer_relevancy_scorable': 'answer_relevancy' in scorable_metrics(row),
            'generator_profile': row['profile'],
            'generator_model': row['model'],
            'judge_model': judge_model,
            'judge_temperature': JUDGE_TEMPERATURE,
            'embeddings_model': EMBEDDINGS_MODEL,
            'run_date': run_date,
        }
        for m in metrics:
            entry[m] = scores[m]
        entry['attempts'] = attempt
        saved[row['id']] = entry
        save()
        print(
            f'id={row["id"]} attempt={attempt} {time.perf_counter() - start:.0f} s '
            + ' '.join(f'{m}={entry[m]:.3f}' for m in METRICS),
            flush=True,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    for row in answers:
        if row['id'] not in saved:
            run(row, scorable_metrics(row), 1 if scorable_metrics(row) else 0)
    for row in answers:  # un reintento de las métricas puntuables que quedaron en NaN
        entry = saved[row['id']]
        nan = [m for m in scorable_metrics(row) if pd.isna(entry[m])]
        if nan and int(entry['attempts']) == 1:
            run(row, nan, 2)
    return pd.DataFrame([saved[a['id']] for a in answers], columns=BENCHMARK_COLUMNS)


def benchmark_summary(results: pd.DataFrame) -> dict:
    """Por métrica: n puntuables, NaN que quedaron, media de las puntuadas y media con 0.

    `mean_scored` es la media de las filas puntuables que el juez calificó (su
    n en `n_scored`). `mean_unscorable_as_zero` divide entre todas las filas
    y cuenta como 0 las no puntuables y las que quedaron en NaN.
    """
    out = {
        'rows': len(results),
        'no_answer': int(results['no_answer'].astype(bool).sum()),
        'retried_ids': results.loc[results['attempts'] == 2, 'id'].tolist(),
    }
    for m in METRICS:
        scorable = results[f'{m}_scorable'].astype(bool)
        values = results[m]
        scored = scorable & values.notna()
        out[m] = {
            'n_scorable': int(scorable.sum()),
            'unscorable_ids': results.loc[~scorable, 'id'].tolist(),
            'n_scored': int(scored.sum()),
            'nan_after_retry_ids': results.loc[scorable & values.isna(), 'id'].tolist(),
            'mean_scored': round(float(values[scored].mean()), 4) if scored.any() else None,
            'mean_unscorable_as_zero': round(float(values.where(scored, 0).mean()), 4),
        }
    return out


def score_benchmark_file(source: Path, output: Path, judge_model: str) -> dict:
    """Puntúa un CSV del benchmark y escribe `<output>.meta.json`; devuelve el resumen."""
    import hashlib
    import subprocess
    from importlib.metadata import version

    answers = load_benchmark_answers(source)
    source_meta_path = source.with_name(source.name + '.meta.json')
    source_meta = json.loads(source_meta_path.read_text()) if source_meta_path.exists() else {}
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ['git', 'status', '--porcelain'], cwd=PROJECT_ROOT, capture_output=True, text=True
    ).stdout.strip()
    meta = {
        'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'scoring_commit': f'{commit}-dirty' if dirty else commit,
        'source_csv': source.resolve().relative_to(PROJECT_ROOT).as_posix(),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_commit': source_meta.get('commit'),
        'generator_profile': answers[0]['profile'] if answers else None,
        'generator_model': answers[0]['model'] if answers else None,
        'judge_model': judge_model,
        'judge_provider': 'ollama',
        'judge_temperature': JUDGE_TEMPERATURE,
        'judge_num_ctx': JUDGE_NUM_CTX,
        'judge_format': 'json',
        'embeddings_model': EMBEDDINGS_MODEL,
        'metrics': METRICS,
        'ragas_version': version('ragas'),
        'questions': 'type = text',
        'n_rows': len(answers),
        'answer_used_as_stored': 'answer column as saved by run_benchmark.py, including the '
        'code-generated Sources block',
        'nan_policy': 'one retry of scorable metrics that came back NaN; remaining NaN reported',
        'openai': 'not used: judge and embeddings are passed explicitly (Ollama and local bge-small)',
        'comparability_with_chunk_runs': (
            f'chunk_1000/chunk_500 used the local judge {JUDGE_MODEL} at temperature 0 (not OpenAI). '
            + (
                'Same judge here, '
                if judge_model == JUDGE_MODEL
                else f'Different judge here ({judge_model}), '
            )
            + 'but those runs scored the RAG chain alone on 12 text questions, while this scores the '
            'full agent (classifier, routing, answer node with a Sources block) on 25: compare '
            'tendencies, not absolute values.'
        ),
    }
    meta_path = output.with_name(output.name + '.meta.json')
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    start = time.perf_counter()
    results = score_benchmark(answers, output, judge_model, date.today().isoformat())
    meta['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    meta['judge_seconds_this_session'] = round(time.perf_counter() - start)
    meta['summary'] = benchmark_summary(results)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return meta['summary']


# =============================================================================
def main(argv: list[str] | None = None) -> None:
    """Responde, califica y guarda eval/results/chunk_<size>.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--limit', type=int, help='solo las primeras N preguntas (prueba corta)')
    parser.add_argument(
        '--ids',
        type=lambda v: [int(x) for x in v.split(',')],
        help='solo estas preguntas, por id separados por comas (ej. 1,2,14)',
    )
    parser.add_argument('--output', type=Path, help='CSV de salida (por defecto chunk_<size>.csv)')
    parser.add_argument(
        '--judge', default=JUDGE_MODEL, help=f'modelo juez de Ollama (por defecto {JUDGE_MODEL})'
    )
    parser.add_argument(
        '--from-benchmark',
        type=Path,
        metavar='CSV',
        help='puntúa las respuestas `type = text` de un CSV de eval/run_benchmark.py '
        '(answer y contexts_json guardados) sin ejecutar el agente; requiere --output',
    )
    args = parser.parse_args(argv)

    if args.from_benchmark:
        if not args.output:
            parser.error('--from-benchmark requires --output')
        print(f'{args.from_benchmark} -> {args.output} | juez {args.judge}')
        print(
            json.dumps(score_benchmark_file(args.from_benchmark, args.output, args.judge), indent=2)
        )
        return

    chunk_size = load_chunking_config().chunk_size
    chroma_dir = load_index_paths().chroma_dir
    questions = select_questions(load_text_questions(), args.ids, args.limit)
    print(
        f'{len(questions)} preguntas | chunk_size={chunk_size} | {chroma_dir} | juez {args.judge}'
    )

    def chain_factory():
        from financial_analyst_agent.rag.chain import get_chain

        return get_chain(grounded=True)

    answers = answer_all(
        chain_factory, questions, ANSWERS_DIR / f'ragas_chunk_{chunk_size}_answers.jsonl'
    )

    start = time.perf_counter()
    results = build_results(
        answers, score(answers, args.judge), date.today().isoformat(), args.judge
    )
    print(f'Juez: {time.perf_counter() - start:.0f} s')

    output = args.output or RESULTS_DIR / f'chunk_{chunk_size}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(summary(results))
    print(f'Guardado en {output}')


# =============================================================================
if __name__ == '__main__':
    main()
