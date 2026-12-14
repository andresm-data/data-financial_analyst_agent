"""Pruebas de eval/build_comparison.py sin base de datos ni modelos."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'eval' / 'build_comparison.py'
spec = importlib.util.spec_from_file_location('build_comparison', SCRIPT)
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

EXPECTED = {
    '30': {'n_rows': 1, 'banks': set(), 'numbers': [1013.2]},
    '31': {'n_rows': 1, 'banks': {'MS'}, 'numbers': [8.2]},
    '32': {'n_rows': 1, 'banks': {'BAC'}, 'numbers': [17.1]},
}


def row(id_, type_='figure', sql='SELECT 1', error='', wrong_route='0'):
    return {
        'id': id_,
        'type': type_,
        'sql': sql,
        'error': error,
        'route': 'numbers',
        'wrong_route': wrong_route,
        'profile': 'p',
        'model': 'm',
    }


def test_sql_accuracy_reruns_sql_and_counts_missing_or_failed_sql_as_wrong():
    rows = [
        row('30'),
        row('31', sql=''),
        row('32', error='query_sql: the query failed'),
        row('1', type_='text'),
    ]
    calls = []

    def fake_rerun(sql):
        calls.append(sql)
        return {'sql': sql, 'rows': [{'difference_usd_bn': 1013.162}], 'error': None}

    correct, total, detail = bc.sql_accuracy(rows, EXPECTED, rerun=fake_rerun)

    assert (correct, total) == (1, 3)
    assert calls == ['SELECT 1']  # sin SQL o con error de la herramienta no se ejecuta
    assert [d['reason'] for d in detail] == ['', 'no SQL (route or error)', 'tool error in the run']


def test_negative_difference_is_wrong_with_the_unchanged_comparator():
    rerun = lambda sql: {  # noqa: E731
        'sql': sql,
        'rows': [{'higher': 'MS', 'difference_usd_bn': -8.249}],
        'error': None,
    }
    assert bc.sql_accuracy([row('31')], EXPECTED, rerun=rerun)[0] == 0


def test_routing_counts_per_type():
    rows = [
        row('1', 'text', wrong_route='0'),
        row('2', 'text', wrong_route='1'),
        row('30', wrong_route='0'),
        row('41', 'control', wrong_route=''),
    ]

    assert bc.routing(rows) == {'all': (2, 3), 'text': (1, 2), 'figure': (1, 1)}


def test_ragas_cell_shows_both_means():
    summary = {
        'faithfulness': {'mean_scored': 0.5958, 'n_scored': 24, 'mean_unscorable_as_zero': 0.572}
    }
    assert bc.ragas_cell(summary, 'faithfulness') == '0.596 (n=24) / 0.572'


def test_write_doc_replaces_only_the_marked_block(tmp_path):
    doc = tmp_path / 'doc.md'
    doc.write_text(f'# Title\n{bc.START}\nold\n{bc.END}\nrest\n', encoding='utf-8')

    bc.write_doc(doc, '| new |')

    assert doc.read_text(encoding='utf-8') == f'# Title\n{bc.START}\n| new |\n{bc.END}\nrest\n'
    with pytest.raises(SystemExit):
        bc.write_doc(_no_markers(tmp_path), 'x')


def _no_markers(tmp_path):
    path = tmp_path / 'plain.md'
    path.write_text('no markers', encoding='utf-8')
    return path
