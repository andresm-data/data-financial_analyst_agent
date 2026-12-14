"""Pruebas de eval/run_benchmark.py sin Ollama ni API: modelos y agentes falsos."""

import csv
import importlib.util
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage

from financial_analyst_agent.pricing import PricingError

SCRIPT = Path(__file__).resolve().parents[1] / 'eval' / 'run_benchmark.py'
spec = importlib.util.spec_from_file_location('run_benchmark', SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

PAID, FREE = 'gpt-6-luna', 'llama3.2:3b'  # 0.10 / 0.50 USD por millón; local gratis


def usage_message(text: str, n_in: int, n_out: int) -> AIMessage:
    return AIMessage(
        content=text,
        usage_metadata={'input_tokens': n_in, 'output_tokens': n_out, 'total_tokens': n_in + n_out},
    )


def base_row(**extra) -> dict:
    row = {c: '' for c in bench.COLUMNS}
    row.update(id='1', type='text', question='q', model=PAID, input_tokens=0, output_tokens=0)
    row.update(extra)
    return row


# =============================================================================
def test_parse_ids():
    assert bench.parse_ids('1,14,26-28,14') == [1, 14, 26, 27, 28]
    assert bench.parse_ids(None) == list(range(1, 41))


def test_counter_sums_every_call_with_usage():
    model = GenericFakeChatModel(
        messages=iter([usage_message('a', 100, 10), usage_message('b', 200, 20)])
    )
    with bench.counting() as counter:
        model.invoke('x')
        model.invoke('y')
    assert (counter.calls, counter.input_tokens, counter.output_tokens, counter.total_tokens) == (
        2,
        300,
        30,
        330,
    )
    assert not counter.incomplete


def test_counter_marks_calls_without_usage_as_incomplete():
    with bench.counting() as counter:
        FakeListChatModel(responses=['no usage']).invoke('x')
    assert counter.calls == 1 and counter.input_tokens == 0 and counter.incomplete


def test_counter_only_counts_inside_the_block():
    model = GenericFakeChatModel(
        messages=iter([usage_message('a', 1, 1), usage_message('b', 5, 5)])
    )
    with bench.counting() as counter:
        model.invoke('x')
    model.invoke('y')
    assert counter.calls == 1 and counter.total_tokens == 2


# =============================================================================
def test_row_cost_by_hand():
    # 3000 / 1e6 * 0.10 + 200 / 1e6 * 0.50 = 0.0003 + 0.0001
    assert bench.row_cost(base_row(input_tokens='3000', output_tokens='200')) == pytest.approx(
        0.0004
    )
    assert bench.row_cost(base_row(model=FREE, input_tokens=9999, output_tokens=9999)) == 0


def test_unknown_model_raises_instead_of_zero():
    with pytest.raises(PricingError):
        bench.row_cost(base_row(model='unpriced-model', input_tokens=1, output_tokens=1))


def test_recompute_costs_rewrites_the_column(tmp_path):
    path = tmp_path / 'run.csv'
    rows = [
        base_row(id='1', input_tokens=3000, output_tokens=200, cost_usd=999),
        base_row(id='2', model=FREE, input_tokens=10, output_tokens=10, cost_usd=999),
    ]
    for row in rows:
        bench.append_row(path, row)
    assert bench.recompute_costs(path) == pytest.approx(0.0004)
    with path.open(encoding='utf-8', newline='') as f:
        assert [float(r['cost_usd']) for r in csv.DictReader(f)] == pytest.approx([0.0004, 0.0])


def test_run_loop_stops_after_the_question_that_passes_the_cap():
    saved = []
    questions = [{'id': str(i)} for i in (1, 2, 3, 4)]
    # cada pregunta: 1M de tokens de entrada = 0.10 USD
    run_one = lambda q: base_row(id=q['id'], input_tokens=1_000_000, output_tokens=0)  # noqa: E731
    executed, spent, reason = bench.run_loop(
        questions, run_one, lambda row, n: saved.append(row['id']), max_cost_usd=0.15
    )
    assert saved == ['1', '2'] and executed == 2 and spent == pytest.approx(0.20)
    assert 'before id 3' in reason


def test_run_loop_counts_previous_cost_on_resume():
    executed, _, reason = bench.run_loop(
        [{'id': '5'}], lambda q: base_row(), lambda row, n: None, max_cost_usd=1.0, spent=1.5
    )
    assert executed == 0 and 'before id 5' in reason


# =============================================================================
# Contadores de error con el grafo real (`make_graph`), nodos de verdad donde se
# cuenta y modelos o cadenas falsas: el validador y DuckDB son los reales.
import duckdb  # noqa: E402
from langchain_core.output_parsers import PydanticOutputParser  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from financial_analyst_agent.agent.classifier import classify_question  # noqa: E402
from financial_analyst_agent.agent.graph import make_graph  # noqa: E402
from financial_analyst_agent.agent.schemas import RouteDecision  # noqa: E402
from financial_analyst_agent.agent.tools import query_sql  # noqa: E402
from financial_analyst_agent.sql.tool import answer_with_sql  # noqa: E402

GOOD_SQL = 'SELECT company, value FROM financials LIMIT 1'
BAD_COLUMN = 'SELECT no_such_column FROM financials LIMIT 1'  # BinderException en DuckDB
UNSAFE = 'DROP TABLE financials'  # rechazado por el validador


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / 'fin.duckdb'
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE financials AS SELECT 'GS' AS company, 1.0 AS value")
    return path


def agent_with(
    db_path, first_sql: str, repairs: list[str], route: str = 'numbers', bad_classifier=False
):
    """`run_agent` falso: el grafo real con una ruta fija (o un clasificador falso que falla)."""

    def classify(state):
        if bad_classifier:  # modelo falso con una ruta que no existe: falla el esquema
            fake = FakeListChatModel(responses=['{"route": "maybe", "reason": "x"}'])
            classify_question(
                state['question'],
                classifier=fake | PydanticOutputParser(pydantic_object=RouteDecision),
            )
        return {'route': route, 'route_reason': 'test'}

    fixes = iter(repairs)
    tool = lambda q: answer_with_sql(  # noqa: E731
        q,
        chain=RunnableLambda(lambda _: first_sql),
        repair=RunnableLambda(lambda _: next(fixes)),
        connect=lambda: duckdb.connect(str(db_path), read_only=True),
    )
    graph = make_graph(
        classify_node=classify,
        sql_node=lambda s: query_sql(s, tool=tool),
        retrieve_node=lambda s: {'sources': []},
        answer_node=lambda s: {'answer': 'done'},
    )

    def run_agent(question, recursion_limit, require_sql_approval):
        return graph.invoke(
            {'question': question, 'require_sql_approval': require_sql_approval},
            {'recursion_limit': recursion_limit},
        )

    return run_agent


def counters(run_agent, expected_route='numbers') -> dict:
    row = bench.run_question(
        {'id': '1', 'type': 'figure', 'question': 'q', 'expected_route': expected_route},
        run_agent,
        recursion_limit=10,
    )
    return {
        k: row[k]
        for k in (
            'bad_args',
            'bad_sql',
            'sql_attempts',
            'wrong_route',
            'error',
            'llm_calls',
            'tokens_incomplete',
        )
    }


def test_sql_ok_first_time(db_path):
    c = counters(agent_with(db_path, GOOD_SQL, []))
    assert (c['bad_args'], c['bad_sql'], c['sql_attempts'], c['wrong_route'], c['error']) == (
        0,
        0,
        1,
        0,
        '',
    )


def test_sql_repaired_after_a_duckdb_error(db_path):
    c = counters(agent_with(db_path, BAD_COLUMN, [GOOD_SQL]))
    assert (c['bad_sql'], c['sql_attempts'], c['error']) == (1, 2, '')


def test_sql_fails_all_three_attempts(db_path):
    c = counters(agent_with(db_path, BAD_COLUMN, [BAD_COLUMN, BAD_COLUMN]))
    assert (c['bad_sql'], c['sql_attempts']) == (3, 3)
    assert c['error'] == 'query_sql: no valid query was found after several attempts'


def test_unsafe_sql_is_one_bad_attempt(db_path):
    c = counters(agent_with(db_path, UNSAFE, []))
    assert (c['bad_sql'], c['sql_attempts']) == (1, 1)
    assert 'rejected by the safety checks' in c['error']


def test_wrong_route_without_sql(db_path):
    c = counters(agent_with(db_path, GOOD_SQL, [], route='text'))
    assert (c['wrong_route'], c['bad_sql'], c['sql_attempts']) == (1, 0, 0)


def test_bad_classifier_output_counts_bad_args_and_wrong_route(db_path):
    c = counters(agent_with(db_path, GOOD_SQL, [], bad_classifier=True))
    assert (c['bad_args'], c['wrong_route'], c['sql_attempts']) == (1, 1, 0)
    assert c['error'] == 'classify: the type of question could not be determined'
    # la llamada del modelo falso no trae uso: no se inventa, se marca
    assert c['llm_calls'] == 1 and c['tokens_incomplete'] is True


def test_control_question_has_no_wrong_route(db_path):
    assert counters(agent_with(db_path, GOOD_SQL, []), expected_route='')['wrong_route'] == ''


def test_summary_totals():
    rows = [
        base_row(
            time_s=t,
            total_tokens=100,
            input_tokens=90,
            output_tokens=10,
            cost_usd=0.001,
            llm_calls=2,
            tokens_incomplete='False',
            error='',
            bad_args=a,
            bad_sql=b,
            sql_attempts=n,
            wrong_route=w,
        )
        for t, a, b, n, w in [(1, 0, 0, 0, 0), (2, 1, 0, 0, 1), (3, 0, 2, 3, 0), (10, 0, 0, 1, '')]
    ]
    s = bench.summarize(rows)
    assert s['latency_s'] == {'mean': 4.0, 'median': 2.5, 'p95': 8.95}
    assert (
        s['bad_args'],
        s['bad_sql'],
        s['sql_attempts'],
        s['wrong_route'],
        s['routed_questions'],
    ) == (1, 2, 4, 1, 3)
    assert s['cost_usd']['total'] == pytest.approx(0.004) and s['tokens']['mean'] == 100
