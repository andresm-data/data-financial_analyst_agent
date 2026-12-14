"""Aprobación humana antes del SQL, sobre el grafo real y con mocks.

`fakes[...].calls` cuenta las llamadas: si `sql` es 0, no se generó ni se
ejecutó SQL. Para ver el resumen de cada caso:
`poetry run pytest --no-cov -s tests/test_agent_approval.py`
"""

import io
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.errors import GraphInterrupt

from financial_analyst_agent.agent import approval, errors, run, tools
from financial_analyst_agent.agent.errors import NOT_APPROVED, failure, guard
from financial_analyst_agent.agent.graph import build_graph
from financial_analyst_agent.agent.limits import RETRY_POLICY, is_transient
from financial_analyst_agent.agent.run import NEEDS_APPROVAL, resume_agent, run_agent
from tests.conftest import ALWAYS, SQL_OK, Flaky

QUESTION = 'How much did Truist earn in 2020?'
REJECTED = failure('query_sql', NOT_APPROVED)


def show(title: str, result: dict, fakes: dict) -> None:
    calls = {name: fake.calls for name, fake in fakes.items()}
    print(
        f'\n=== {title}\nstatus={result.get("status", "final")} calls={calls}\n'
        f'{result.get("answer") or result["message"]}'
    )


def pause(fakes: dict, question: str = QUESTION) -> str:
    """Lanza una pregunta con aprobación, comprueba la pausa y devuelve el thread_id."""
    result = run_agent(question, require_sql_approval=True)
    show('paused', result, fakes)
    assert result['status'] == NEEDS_APPROVAL and 'answer' not in result
    assert fakes['sql'].calls == 0 and fakes['llm'].calls == 0
    return result['thread_id']


# =============================================================================
def test_approval_is_off_by_default_and_numbers_runs_without_a_pause(mocks):
    assert approval.load_require_sql_approval() is False
    fakes = mocks('numbers')
    state = run_agent(QUESTION)
    show('off (default)', state, fakes)
    assert 'status' not in state and state['answer'].startswith('Storms')
    assert state['rows'] == SQL_OK['rows'] and not state['error'] and fakes['sql'].calls == 1


def test_pause_message_shows_question_and_route_but_no_sql(mocks):
    mocks('numbers')
    result = run_agent(QUESTION, require_sql_approval=True)
    assert set(result) == {'status', 'thread_id', 'question', 'message'}
    assert result['question'] == QUESTION
    for text in (QUESTION, 'Route: numbers', 'read-only SQL query', '"yes"'):
        assert text in result['message']
    assert 'SELECT' not in result['message']


@pytest.mark.parametrize('decision', ['yes', 'YES', '  Yes \n'])
def test_yes_runs_the_sql_once_and_answers(mocks, decision):
    fakes = mocks('numbers')
    thread_id = pause(fakes)
    state = resume_agent(thread_id, decision)
    show(f'resumed with {decision!r}', state, fakes)
    assert fakes['sql'].calls == 1 and fakes['classify'].calls == 1
    assert state['answer'].startswith('Storms') and not state['error']


@pytest.mark.parametrize(
    'decision',
    [
        'no',
        '',
        ' ',
        'y',
        'yes!',
        'yes please',
        'sí',
        'ok',
        'true',
        None,
        True,
        1,
        {},
        {'x': 'yes'},
        ['yes'],
    ],
)
def test_any_other_reply_rejects_and_never_runs_the_sql(mocks, decision):
    fakes = mocks('numbers')
    state = resume_agent(pause(fakes), decision)
    show(f'resumed with {decision!r}', state, fakes)
    assert fakes['sql'].calls == 0 and fakes['llm'].calls == 0
    assert state['error'] == [REJECTED] and not state.get('rows') and not state.get('sql')
    assert 'was not run: it was not approved' in state['answer']


@pytest.mark.parametrize('route', ['text', 'out_of_scope'])
def test_routes_without_sql_do_not_pause(mocks, route):
    fakes = mocks(route)
    state = run_agent(QUESTION, require_sql_approval=True)
    show(f'on, {route} route', state, fakes)
    assert 'status' not in state and state['answer'] and fakes['sql'].calls == 0


# =============================================================================
def test_both_route_pauses_after_retrieval_and_does_not_repeat_it(mocks):
    fakes = mocks('both')
    thread_id = pause(fakes)
    assert fakes['retrieve'].calls == 1
    assert build_graph().get_state(run.make_config(thread_id, 10)).next == ('query_sql',)
    state = resume_agent(thread_id, 'yes')
    show('both, yes', state, fakes)
    assert {name: f.calls for name, f in fakes.items()} == {
        'classify': 1,
        'retrieve': 1,
        'sql': 1,
        'llm': 1,
    }
    assert len(state['sources']) == 1 and state['rows'] == SQL_OK['rows']


def test_both_route_rejected_answers_with_the_text_and_says_so(mocks):
    fakes = mocks('both')
    state = resume_agent(pause(fakes), 'no')
    show('both, no', state, fakes)
    assert fakes['sql'].calls == 0 and fakes['retrieve'].calls == 1
    assert state['answer'].startswith('Storms') and 'financials table' not in state['answer']
    assert state['answer'].endswith(errors.incomplete_note([REJECTED]))


def test_both_route_rejected_drops_an_invented_figure(mocks):
    fakes = mocks(
        'both', llm=Flaky(AIMessage('Truist earned USD 12.7 billion (financials table).'))
    )
    state = resume_agent(pause(fakes), 'no')
    assert '12.7' not in state['answer'] and state['answer'].startswith('I do not know')
    assert 'was not approved' in state['answer']


def test_two_threads_do_not_mix(mocks):
    fakes = mocks('numbers')
    first, second = pause(fakes, 'Question A?'), pause(fakes, 'Question B?')
    assert first != second

    rejected = resume_agent(second, 'no')
    assert rejected['question'] == 'Question B?' and fakes['sql'].calls == 0
    assert rejected['error'] == [REJECTED]
    approved = resume_agent(first, 'yes')
    assert approved['question'] == 'Question A?' and fakes['sql'].calls == 1
    assert not approved['error']


@pytest.mark.parametrize('decision', ['yes', 'no'])
def test_a_finished_run_cannot_be_resumed_again(mocks, decision):
    fakes = mocks('numbers')
    thread_id = pause(fakes)
    resume_agent(thread_id, decision)
    calls = fakes['sql'].calls
    assert resume_agent(thread_id, 'yes') == {'question': QUESTION, 'answer': run.NOTHING_TO_RESUME}
    assert fakes['sql'].calls == calls


def test_unknown_thread_does_not_start_a_new_run(mocks):
    fakes = mocks('numbers')
    assert resume_agent('unknown', 'yes')['answer'] == run.NOTHING_TO_RESUME
    assert all(fake.calls == 0 for fake in fakes.values())


def test_error_while_resuming_does_not_escape(mocks, monkeypatch):
    monkeypatch.setattr(run, 'build_graph', Flaky(exc=RuntimeError('/secret'), failures=ALWAYS))
    assert resume_agent('x', 'yes')['answer'] == run.UNEXPECTED_MESSAGE


# =============================================================================
def test_guard_lets_graph_interrupt_through(caplog):
    """Con un `except Exception` sin más, `guard` convertiría la pausa en un error."""
    node = Flaky(exc=GraphInterrupt(()), failures=ALWAYS)
    runtime = SimpleNamespace(execution_info=SimpleNamespace(node_attempt=1))
    with pytest.raises(GraphInterrupt):
        guard('query_sql', node)({'question': 'q'}, runtime)
    assert node.calls == 1 and 'failed' not in caplog.text


def test_graph_interrupt_is_not_retried(mocks, monkeypatch):
    assert not is_transient(GraphInterrupt(())) and RETRY_POLICY.retry_on is is_transient
    mocks('numbers')
    checks = []
    monkeypatch.setattr(
        tools, 'sql_approved', lambda s: checks.append(1) or approval.sql_approved(s)
    )
    result = run_agent(QUESTION, require_sql_approval=True)
    assert result['status'] == NEEDS_APPROVAL and len(checks) == 1


def test_retry_after_yes_keeps_the_approval(mocks):
    fakes = mocks('numbers', sql=Flaky(SQL_OK, ConnectionError('down'), failures=1))
    state = resume_agent(pause(fakes), 'yes')
    assert 'status' not in state and fakes['sql'].calls == 2 and not state['error']


# =============================================================================
def write_config(tmp_path, value: str):
    path = tmp_path / 'agent.yaml'
    path.write_text(f'require_sql_approval: {value}\n', encoding='utf-8')
    return path


def test_run_agent_uses_the_config_and_the_argument_overrides_it(mocks, monkeypatch):
    fakes = mocks('numbers')
    monkeypatch.setattr(run, 'load_require_sql_approval', lambda: True)
    assert run_agent(QUESTION)['status'] == NEEDS_APPROVAL and fakes['sql'].calls == 0
    assert 'status' not in run_agent(QUESTION, require_sql_approval=False)
    assert fakes['sql'].calls == 1


def test_resume_keeps_the_setting_of_the_run(mocks, monkeypatch):
    """Si el archivo se apaga durante la pausa, un "no" sigue rechazando."""
    fakes = mocks('numbers')
    monkeypatch.setattr(run, 'load_require_sql_approval', lambda: True)
    thread_id = run_agent(QUESTION)['thread_id']
    for module in (run, approval):
        monkeypatch.setattr(module, 'load_require_sql_approval', lambda: False)
    assert resume_agent(thread_id, 'no')['error'] == [REJECTED]
    assert fakes['sql'].calls == 0


def test_config_must_be_a_boolean(tmp_path):
    assert approval.load_require_sql_approval(write_config(tmp_path, 'true')) is True
    with pytest.raises(ValueError):
        approval.load_require_sql_approval(write_config(tmp_path, '"false"'))


def test_bad_config_does_not_run_the_sql(mocks, monkeypatch):
    fakes = mocks('numbers')
    monkeypatch.setattr(
        run, 'load_require_sql_approval', Flaky(exc=ValueError('bad'), failures=ALWAYS)
    )
    assert run_agent(QUESTION)['answer'] == run.UNEXPECTED_MESSAGE
    assert fakes['sql'].calls == 0


def test_node_without_the_state_field_uses_the_config(monkeypatch):
    """Quien use el grafo sin `run_agent` tampoco se salta el ajuste."""
    asked = []
    monkeypatch.setattr(approval, 'load_require_sql_approval', lambda: True)
    monkeypatch.setattr(approval, 'interrupt', lambda message: asked.append(message) or 'no')
    tool = Flaky(SQL_OK)
    assert tools.query_sql({'question': 'q'}, tool=tool) == {'error': [REJECTED]}
    assert len(asked) == 1 and tool.calls == 0


@pytest.mark.parametrize(
    'reply, sql_calls', [('yes\n', 1), ('no\n', 0), ('', 0)]
)  # '' = sin terminal
def test_command_line_asks_for_approval(mocks, monkeypatch, capsys, reply, sql_calls):
    fakes = mocks('numbers')
    monkeypatch.setattr(run, 'load_require_sql_approval', lambda: True)
    monkeypatch.setattr('sys.argv', ['run', QUESTION])
    monkeypatch.setattr('sys.stdin', io.StringIO(reply))
    run.main()
    out = capsys.readouterr().out
    assert QUESTION in out and fakes['sql'].calls == sql_calls
    assert ('was not approved' in out) == (sql_calls == 0)
