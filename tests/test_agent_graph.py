"""Pruebas del grafo del agente con nodos falsos (sin Ollama, Chroma ni DuckDB)."""

from pathlib import Path

import pytest

from financial_analyst_agent.agent import graph as g
from financial_analyst_agent.agent.refuse import refuse_message
from financial_analyst_agent.agent.schemas import ROUTES


def fake_graph(route: str):
    return g.make_graph(
        classify_node=lambda s: {'route': route, 'route_reason': 'fake'},
        retrieve_node=lambda s: {'sources': []},
        sql_node=lambda s: {'sql': 'SELECT 1', 'rows': []},
        answer_node=lambda s: {'answer': 'fake answer'},
    )


def node_order(graph, question: str = 'q') -> list[str]:
    return [
        node
        for update in graph.stream({'question': question}, stream_mode='updates')
        for node in update
    ]


def test_every_route_has_a_target():
    assert set(g.ROUTE_TARGETS) == set(ROUTES)
    g.check_routes()
    with pytest.raises(ValueError):
        g.check_routes({r: 'refuse' for r in ROUTES[:-1]})


@pytest.mark.parametrize(
    'route, expected',
    [
        ('text', ['classify', 'retrieve_text', 'answer']),
        ('numbers', ['classify', 'query_sql', 'answer']),
        ('both', ['classify', 'retrieve_text', 'query_sql', 'answer']),
        ('out_of_scope', ['classify', 'refuse']),
    ],
)
def test_route_visits_expected_nodes(route, expected):
    assert node_order(fake_graph(route)) == expected


def test_refuse_is_fixed_message():
    state = fake_graph('out_of_scope').invoke({'question': 'Should I buy?'})
    assert state['answer'] == refuse_message()


def test_build_graph_compiles_once():
    assert g.build_graph() is g.build_graph()
    assert set(g.build_graph().get_graph().nodes) == {
        '__start__',
        'classify',
        'retrieve_text',
        'query_sql',
        'answer',
        'refuse',
        '__end__',
    }


def test_retrieve_text_edges_use_route_names():
    assert g.route_after_retrieve({'route': 'both'}) == 'both'
    assert g.route_after_retrieve({'route': 'text'}) == 'text'
    mermaid = g.build_graph().get_graph().draw_mermaid()
    assert 'retrieve_text -. &nbsp;both&nbsp; .-> query_sql' in mermaid
    assert 'retrieve_text -. &nbsp;text&nbsp; .-> answer' in mermaid


def test_failed_classify_goes_to_answer_before_reading_the_route():
    assert g.route_after_classify({'error': [{'node': 'classify'}]}) == 'error'
    assert g.route_after_classify({'error': [], 'route': 'text'}) == 'text'
    assert g.CLASSIFY_TARGETS['error'] == 'answer' and 'error' not in ROUTES


def test_doc_mermaid_matches_the_compiled_graph():
    doc = (Path(__file__).resolve().parents[1] / 'docs' / 'agent_graph.md').read_text(
        encoding='utf-8'
    )
    mermaid = g.build_graph().get_graph().draw_mermaid().strip()
    assert f'```mermaid\n{mermaid}\n```' in doc
