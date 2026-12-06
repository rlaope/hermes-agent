"""pre_llm_call receives the session's tool names, so a hook can avoid naming tools the model cannot call."""

from types import SimpleNamespace


def _collect(monkeypatch, agent):
    from agent.turn_context import _collect_pre_llm_call_context

    seen = {}

    def fake_invoke_hook(name, **kwargs):
        seen["name"] = name
        seen.update(kwargs)
        return []

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", fake_invoke_hook)
    _collect_pre_llm_call_context(
        agent, effective_task_id="task", turn_id="turn", original_user_message="hi",
        messages=[], conversation_history=[],
    )
    return seen


def test_pre_llm_call_gets_sorted_session_tool_names(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = SimpleNamespace(session_id="s1", model="m", valid_tool_names={"terminal", "read_file", "tool_search"})
    seen = _collect(monkeypatch, agent)
    assert seen["name"] == "pre_llm_call"
    assert seen["tool_names"] == ["read_file", "terminal", "tool_search"]


def test_pre_llm_call_tool_names_empty_without_tools(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen = _collect(monkeypatch, SimpleNamespace(session_id="s1", model="m"))
    assert seen["tool_names"] == []


def test_pre_llm_call_tool_names_leave_out_a_tool_the_session_lacks(monkeypatch, tmp_path):
    """A session whose skills toolset is off must not report skill_view."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = SimpleNamespace(session_id="s1", model="m", valid_tool_names={"terminal", "patch"})
    assert "skill_view" not in _collect(monkeypatch, agent)["tool_names"]
