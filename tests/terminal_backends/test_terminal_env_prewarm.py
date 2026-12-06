"""Turn-start prewarm of the local terminal env (terminal_backends.lifecycle.start_task_env_prewarm).

The prewarm must create the env the terminal tool would create (same cache key, same per-task
creation lock), never a second one, never for a remote backend, and under the turn's own
session key so two sessions never share a prewarmed env.
"""

import contextvars
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import gateway.session_context as sc
import terminal_backends.backends as ttb
import tools.terminal_tool as tt
from terminal_backends.lifecycle import get_active_env, start_task_env_prewarm


def _plan(task_id):
    return tt._plan_execution("true", task_id=task_id, timeout=None, background=False, _host_local=False)


@pytest.fixture
def clean_envs():
    keys = []
    yield keys
    for key in keys:
        tt._active_environments.pop(key, None)
        tt._last_activity.pop(key, None)
        tt._creation_locks.pop(key, None)


def test_prewarm_creates_the_env_the_first_terminal_call_uses(monkeypatch, clean_envs):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    task_id = "prewarm-reuse"
    clean_envs.append(tt._resolve_container_task_id(task_id))
    fake = SimpleNamespace()
    with patch.object(ttb, "_create_environment", return_value=fake) as create:
        thread = start_task_env_prewarm(task_id)
        thread.join(10)
        assert thread.daemon
        assert get_active_env(task_id) is fake
        assert tt._acquire_env(_plan(task_id), task_id) is fake
    create.assert_called_once()


def test_first_call_during_prewarm_waits_for_it_instead_of_creating_another(monkeypatch, clean_envs):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    task_id = "prewarm-race"
    clean_envs.append(tt._resolve_container_task_id(task_id))
    started, release = threading.Event(), threading.Event()
    got = []

    def blocked_create(**_kwargs):
        started.set()
        release.wait(10)
        return SimpleNamespace()

    with patch.object(ttb, "_create_environment", side_effect=blocked_create) as create:
        thread = start_task_env_prewarm(task_id)
        assert started.wait(10)
        caller = threading.Thread(target=lambda: got.append(tt._acquire_env(_plan(task_id), task_id)), daemon=True)
        caller.start()
        caller.join(0.2)
        assert caller.is_alive(), "the first call must wait on the creation lock, not build its own env"
        release.set()
        caller.join(10)
        thread.join(10)
    create.assert_called_once()
    assert got and get_active_env(task_id) is got[0]


def test_remote_backend_is_not_prewarmed(monkeypatch, clean_envs):
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_SSH_HOST", "example.invalid")
    task_id = "prewarm-ssh"
    clean_envs.append(tt._resolve_container_task_id(task_id))
    with patch.object(ttb, "_create_environment") as create:
        start_task_env_prewarm(task_id).join(10)
    create.assert_not_called()
    assert get_active_env(task_id) is None


@pytest.mark.parametrize(("tool_names", "expected"), [({"terminal", "read_file"}, ["t1"]), ({"read_file"}, [])])
def test_turn_start_prewarms_only_sessions_with_the_terminal_tool(tool_names, expected):
    from agent.turn_context import _prewarm_terminal_env

    started = []
    with patch("terminal_backends.lifecycle.start_task_env_prewarm", side_effect=started.append):
        _prewarm_terminal_env(SimpleNamespace(valid_tool_names=tool_names), "t1")
    assert started == expected


def test_prewarm_keys_each_session_by_its_own_session_key(monkeypatch, clean_envs):
    """The worker runs in the turn's context: session A's prewarm never lands under session B's key."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(sc, "_session_context_engaged", sc._session_context_engaged)

    def prewarm_as(session_key):
        sc.set_session_vars(session_key=session_key)
        return start_task_env_prewarm("shared-task-id")

    with patch.object(ttb, "_create_environment", side_effect=lambda **kw: SimpleNamespace(key=kw["task_id"])):
        for session_key in ("prewarm-sess-a", "prewarm-sess-b"):
            clean_envs.append(f"session:{session_key}")
            contextvars.copy_context().run(prewarm_as, session_key).join(10)
    assert tt._active_environments["session:prewarm-sess-a"].key == "session:prewarm-sess-a"
    assert tt._active_environments["session:prewarm-sess-b"].key == "session:prewarm-sess-b"
