"""A model that thinks and then deliberately says nothing is a silence, not a provider fault.

Reasoning models told to stay quiet return a clean ``stop`` whose usage proves generated
(hidden/omitted) thinking tokens while neither content nor reasoning text reaches the client.
Retrying re-bills the whole input and a fallback provider answers the message the primary
model chose to leave unanswered. Two such attempts end the turn as ``declined_reply``.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import empty_response_guard as guard


def _usage(completion_tokens, reasoning_tokens):
    return SimpleNamespace(
        prompt_tokens=41_158, completion_tokens=completion_tokens,
        total_tokens=41_158 + completion_tokens,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )


def _silent_response(completion_tokens=200, reasoning_tokens=198, usage=True):
    message = SimpleNamespace(content="", tool_calls=None, reasoning=None, reasoning_content=None,
                              reasoning_details=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="test/model",
                           usage=_usage(completion_tokens, reasoning_tokens) if usage else None)


def _text_response(text):
    response = _silent_response()
    response.choices[0].message.content = text
    return response


@pytest.fixture
def loop_agent(monkeypatch):
    from run_agent import AIAgent

    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent._fallback_chain = [{"provider": "openrouter", "model": "other/model"}]
    # One provider hop is available; a second activation finds the chain exhausted.
    agent._try_activate_fallback = MagicMock(side_effect=[True, False])
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *_a, **_k: 0)
    monkeypatch.setattr("agent.turn_empty_response.interruptible_backoff_sleep", lambda *_a, **_k: None)
    monkeypatch.setattr(agent, "_persist_session", MagicMock())
    monkeypatch.setattr(agent, "_save_trajectory", MagicMock())
    monkeypatch.setattr(agent, "_cleanup_task_resources", MagicMock())
    return agent


def test_hidden_thinking_then_nothing_ends_quietly_without_fallback(loop_agent):
    loop_agent.client.chat.completions.create.side_effect = lambda **_k: _silent_response()

    result = loop_agent.run_conversation(
        "be quiet now", conversation_history=[{"role": "user", "content": "hi"},
                                              {"role": "assistant", "content": "hello"}],
    )

    assert loop_agent.client.chat.completions.create.call_count == 2
    loop_agent._try_activate_fallback.assert_not_called()
    assert result["turn_exit_reason"] == "declined_reply"
    assert result["final_response"] == ""
    assert result["failed"] is False
    assert result["messages"][-1]["role"] == "assistant"
    assert result["messages"][-1]["content"] == "[SILENT]"

    from gateway.response_filters import is_intentional_silence_agent_result
    assert is_intentional_silence_agent_result(result, result["final_response"]) is True


def test_a_reply_on_the_retry_is_delivered(loop_agent):
    def respond(**_k):
        if loop_agent.client.chat.completions.create.call_count == 1:
            return _silent_response()
        return _text_response("here is the answer")

    loop_agent.client.chat.completions.create.side_effect = respond
    result = loop_agent.run_conversation("question")

    assert result["final_response"] == "here is the answer"
    assert result["turn_exit_reason"] != "declined_reply"


def test_zero_output_empties_still_reach_the_fallback(loop_agent):
    """No generated tokens at all is a provider-side empty: the fallback chain still runs."""
    loop_agent.client.chat.completions.create.side_effect = (
        lambda **_k: _silent_response(completion_tokens=0, reasoning_tokens=0))
    loop_agent._try_activate_fallback.side_effect = None
    loop_agent._try_activate_fallback.return_value = False

    result = loop_agent.run_conversation("question")

    loop_agent._try_activate_fallback.assert_called_once()
    assert result["turn_exit_reason"] == "empty_response_exhausted"


class TestDeclinedReplyGuard:
    def _agent(self):
        return SimpleNamespace(model="m", provider="p", api_mode="chat_completions", base_url=None,
                               api_key=None, _empty_content_retries=0)

    def _record(self, agent, response, finish_reason="stop", observed=False):
        guard.record_empty_attempt(agent, finish_reason=finish_reason, response=response,
                                   observed_generation=observed)
        agent._empty_content_retries += 1

    def test_two_hidden_generation_stops_decline(self):
        agent = self._agent()
        self._record(agent, _silent_response())
        assert guard.declined_reply(agent) is False
        self._record(agent, _silent_response())
        assert guard.declined_reply(agent) is True

    def test_missing_usage_never_declines(self):
        agent = self._agent()
        self._record(agent, _silent_response(usage=False))
        self._record(agent, _silent_response(usage=False))
        assert guard.declined_reply(agent) is False

    def test_visible_reasoning_never_declines(self):
        agent = self._agent()
        self._record(agent, _silent_response(), observed=True)
        self._record(agent, _silent_response(), observed=True)
        assert guard.declined_reply(agent) is False

    def test_length_stop_never_declines(self):
        agent = self._agent()
        self._record(agent, _silent_response(), finish_reason="length")
        self._record(agent, _silent_response(), finish_reason="length")
        assert guard.declined_reply(agent) is False

    def test_disabled_guard_never_declines(self):
        agent = self._agent()
        agent._empty_guard_enabled = False
        self._record(agent, _silent_response())
        self._record(agent, _silent_response())
        assert guard.declined_reply(agent) is False
