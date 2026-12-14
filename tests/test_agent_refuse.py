"""Pruebas del nodo `refuse`: mensaje fijo, sin modelo y sin el motivo del clasificador."""

import logging
import re

from financial_analyst_agent.agent import refuse as r
from financial_analyst_agent.agent.run import run_agent
from financial_analyst_agent.sql.prompt import load_metric_names
from tests.test_classifier import MAX_SIMILARITY, eval_questions, max_similarity


def test_out_of_scope_gets_the_fixed_reply_and_the_reason_only_in_the_log(mocks, caplog):
    caplog.set_level(logging.INFO)
    fakes = mocks('out_of_scope')
    answer = run_agent('Should I buy JPM stock?')['answer']
    assert answer == r.refuse_message()
    assert 'investment advice or predictions' in answer
    assert fakes['retrieve'].calls == fakes['sql'].calls == fakes['llm'].calls == 0
    assert 'secret reason' in caplog.text and 'secret reason' not in answer


def test_offer_uses_the_metrics_file_and_has_no_figures():
    message = r.refuse_message()
    for synonyms in load_metric_names().values():
        assert synonyms[0] in message
    assert {metric for metric, _ in r.EXAMPLES if metric} <= set(load_metric_names())
    assert set(re.findall(r'\d+', message)) == {'10', '2020', '2024'}  # "10-K" y los años


def test_examples_are_not_in_the_eval_set():
    for line in r.refuse_message().splitlines():
        if line.startswith('  - '):
            ratio, closest = max_similarity(line[4:], eval_questions())
            assert ratio <= MAX_SIMILARITY, (line, closest, ratio)
