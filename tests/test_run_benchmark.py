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
    return AIMessage(content=text, usage_metadata={
        'input_tokens': n_in, 'output_tokens': n_out, 'total_tokens': n_in + n_out})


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
    model = GenericFakeChatModel(messages=iter([usage_message('a', 100, 10), usage_message('b', 200, 20)]))
    with bench.counting() as counter:
        model.invoke('x')
        model.invoke('y')
    assert (counter.calls, counter.input_tokens, counter.output_tokens, counter.total_tokens) == (2, 300, 30, 330)
    assert not counter.incomplete


def test_counter_marks_calls_without_usage_as_incomplete():
    with bench.counting() as counter:
        FakeListChatModel(responses=['no usage']).invoke('x')
    assert counter.calls == 1 and counter.input_tokens == 0 and counter.incomplete


def test_counter_only_counts_inside_the_block():
    model = GenericFakeChatModel(messages=iter([usage_message('a', 1, 1), usage_message('b', 5, 5)]))
    with bench.counting() as counter:
        model.invoke('x')
    model.invoke('y')
    assert counter.calls == 1 and counter.total_tokens == 2


# =============================================================================
def test_row_cost_by_hand():
    # 3000 / 1e6 * 0.10 + 200 / 1e6 * 0.50 = 0.0003 + 0.0001
    assert bench.row_cost(base_row(input_tokens='3000', output_tokens='200')) == pytest.approx(0.0004)
    assert bench.row_cost(base_row(model=FREE, input_tokens=9999, output_tokens=9999)) == 0


def test_unknown_model_raises_instead_of_zero():
    with pytest.raises(PricingError):
        bench.row_cost(base_row(model='unpriced-model', input_tokens=1, output_tokens=1))


def test_recompute_costs_rewrites_the_column(tmp_path):
    path = tmp_path / 'run.csv'
    rows = [base_row(id='1', input_tokens=3000, output_tokens=200, cost_usd=999),
            base_row(id='2', model=FREE, input_tokens=10, output_tokens=10, cost_usd=999)]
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
    executed, spent, reason = bench.run_loop(questions, run_one, lambda row, n: saved.append(row['id']),
                                             max_cost_usd=0.15)
    assert saved == ['1', '2'] and executed == 2 and spent == pytest.approx(0.20)
    assert 'before id 3' in reason


def test_run_loop_counts_previous_cost_on_resume():
    executed, _, reason = bench.run_loop([{'id': '5'}], lambda q: base_row(), lambda row, n: None,
                                         max_cost_usd=1.0, spent=1.5)
    assert executed == 0 and 'before id 5' in reason
