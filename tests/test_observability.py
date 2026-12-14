"""Pruebas del tracing opcional con Langfuse (sin red: el handler es falso)."""

import logging

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from financial_analyst_agent import observability
from financial_analyst_agent.agent import run

FAKE_PK, FAKE_SK = 'pk-lf-test-public', 'sk-lf-test-secret'


class FakeHandler(BaseCallbackHandler):
    def __init__(self, trace_context=None):
        self.trace_context = trace_context


@pytest.fixture
def env(monkeypatch):
    """Entorno controlado: sin `.env`, sin claves y con el tracing permitido."""
    monkeypatch.setattr(observability, 'load_dotenv', lambda *a, **k: None)
    monkeypatch.setattr(observability, 'resolve_profile', lambda: 'local')
    monkeypatch.setattr(observability, '_last_trace_id', None)
    for name in (*observability.KEY_VARS, *observability.BASE_URL_VARS, observability.ENABLED_VAR):
        monkeypatch.delenv(name, raising=False)

    def set_keys(handler_cls=FakeHandler):
        monkeypatch.setenv('LANGFUSE_PUBLIC_KEY', FAKE_PK)
        monkeypatch.setenv('LANGFUSE_SECRET_KEY', FAKE_SK)
        monkeypatch.setattr('langfuse.langchain.CallbackHandler', handler_cls)

    return set_keys


# =============================================================================
def test_without_keys_tracing_is_off_and_logged_once(env, caplog):
    caplog.set_level(logging.INFO, logger=observability.__name__)
    config = run.make_config('t1', 10)
    assert observability.with_tracing(config) is config
    assert observability.with_tracing(config) is config
    assert observability.last_trace_id() is None
    observability.flush()  # no hace nada y no falla
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ['Langfuse tracing disabled: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY not set']


def test_enabled_flag_false_wins_over_keys(env, monkeypatch):
    env()
    monkeypatch.setenv(observability.ENABLED_VAR, 'false')
    assert not observability.tracing_enabled()


def test_with_keys_adds_handler_tag_and_session(env, caplog):
    caplog.set_level(logging.INFO, logger=observability.__name__)
    env()
    traced = observability.with_tracing(run.make_config('t1', 10))
    handler = traced['callbacks'][0]
    assert isinstance(handler, FakeHandler)
    assert traced['metadata'] == {
        'langfuse_trace_name': 'financial-analyst-agent',
        'langfuse_tags': ['llm_profile:local'],
        'langfuse_session_id': 't1',
    }
    assert traced['recursion_limit'] == 10 and traced['configurable'] == {'thread_id': 't1'}
    trace_id = handler.trace_context['trace_id']
    assert len(trace_id) == 32 and observability.last_trace_id() == trace_id
    assert 'https://cloud.langfuse.com' in caplog.text  # sin LANGFUSE_BASE_URL, el SDK usa Cloud


def test_trace_id_comes_from_thread_id(env):
    """Run y resume con el mismo thread_id comparten traza; otra pregunta no."""
    env()

    def trace_id(thread_id):
        handler = observability.with_tracing(run.make_config(thread_id, 10))['callbacks'][0]
        return handler.trace_context['trace_id']

    assert trace_id('a') == trace_id('a') != trace_id('b')


def test_handler_failure_skips_tracing_without_leaking_keys(env, caplog):
    def broken(trace_context=None):
        raise RuntimeError(f'bad keys {FAKE_PK} {FAKE_SK}')

    env(broken)
    config = run.make_config('t1', 10)
    assert observability.with_tracing(config) is config
    assert 'Langfuse tracing skipped for this run (RuntimeError)' in caplog.text
    assert FAKE_PK not in caplog.text and FAKE_SK not in caplog.text


def test_unknown_profile_gives_unknown_tag(env, monkeypatch):
    env()
    monkeypatch.setattr(
        observability, 'resolve_profile', lambda: (_ for _ in ()).throw(ValueError())
    )
    tags = observability.with_tracing(run.make_config('t1', 10))['metadata']['langfuse_tags']
    assert tags == ['llm_profile:unknown']


def test_flush_errors_are_swallowed(env, monkeypatch, caplog):
    env()

    class Client:
        def flush(self):
            raise ConnectionError('down')

    monkeypatch.setattr('langfuse.get_client', lambda: Client())
    observability.flush()
    assert 'Langfuse flush failed (ConnectionError)' in caplog.text


# =============================================================================
@pytest.mark.parametrize('call', ['run', 'resume'])
def test_run_and_resume_pass_the_traced_config_to_the_graph(env, monkeypatch, call):
    env()
    seen = {}

    class FakeGraph:
        def invoke(self, graph_input, config):
            seen.update(config)
            return {'question': 'q', 'answer': 'ok'}

        def get_state(self, config):
            assert 'callbacks' not in config
            return type('Snap', (), {'values': {'question': 'q'}, 'interrupts': ('pause',)})()

    monkeypatch.setattr(run, 'build_graph', lambda: FakeGraph())
    result = (
        run.run_agent('q', require_sql_approval=False)
        if call == 'run'
        else run.resume_agent('t9', 'yes')
    )
    assert result['answer'] == 'ok'
    assert isinstance(seen['callbacks'][0], FakeHandler)
    assert seen['metadata']['langfuse_tags'] == ['llm_profile:local']
    if call == 'resume':
        assert seen['metadata']['langfuse_session_id'] == 't9'


def test_agent_still_answers_when_tracing_is_off(mocks):
    mocks('text')
    assert run.run_agent('q')['answer'].startswith('Storms')
