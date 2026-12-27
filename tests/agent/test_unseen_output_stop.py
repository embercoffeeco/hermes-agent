"""Chat replies that point at tool output the user cannot see get one restate nudge (Telegram, 2026-12-20)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.unseen_output_stop import _turn_called_tool, build_unseen_output_nudge, refers_to_unseen_output
from run_agent import AIAgent


@pytest.mark.parametrize("text", [
    "Done. See above for the list.", "It is the last result above.", "As shown above, two failed.",
    "Details are in the tool output.", "The output above has the totals.", "See the last result.",
])
def test_pointers_at_unseen_output_are_detected(text):
    assert refers_to_unseen_output(text)


@pytest.mark.parametrize("text", [
    "Orders above $10 ship free.", "Sales were above average this week.", "Here are the three totals: 4, 5, 6.",
    "From the tool output, 42 records were imported.", "The last result is 42.",
])
def test_ordinary_prose_is_not_a_pointer(text):
    assert not refers_to_unseen_output(text)


def test_nudge_needs_a_chat_platform_a_tool_this_turn_and_no_earlier_nudge():
    ran_tool = [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": []}, {"role": "tool", "content": "x"}]
    telegram = SimpleNamespace(platform="telegram")
    assert build_unseen_output_nudge(telegram, "see above", ran_tool)
    assert not build_unseen_output_nudge(SimpleNamespace(platform="cli"), "see above", ran_tool)
    assert not build_unseen_output_nudge(telegram, "see above", ran_tool[:1])
    assert not build_unseen_output_nudge(SimpleNamespace(platform="telegram", _unseen_output_nudges=1), "see above", ran_tool)
    assert not _turn_called_tool([*ran_tool, {"role": "user", "content": "next"}])
    assert _turn_called_tool([*ran_tool, {"role": "user", "content": "verify", "_verification_stop_synthetic": True}])


def test_a_late_lsp_note_does_not_hide_this_turns_tool_call():
    """The late-LSP gate appends an unflagged user row after the tool result (CodeRabbit, fork PR #4)."""
    turn = [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": []}, {"role": "tool", "content": "x"},
            {"role": "assistant", "content": "done"}, {"role": "user", "content": "[System note: the language server ...]"}]
    assert not build_unseen_output_nudge(SimpleNamespace(platform="telegram"), "See the tool output.", turn)
    assert build_unseen_output_nudge(SimpleNamespace(platform="telegram", _lsp_turn_end_notes=1), "See the tool output.", turn)


def test_a_stall_continuation_nudge_is_not_a_new_user_message():
    from session_rules.turns import _CODEX_ACK_CONTINUATION_NUDGE, _DEGENERATE_FINAL_NUDGE

    ran_tool = [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": []}, {"role": "tool", "content": "x"}]
    for nudge in (_CODEX_ACK_CONTINUATION_NUDGE, _DEGENERATE_FINAL_NUDGE):
        turn = [*ran_tool, {"role": "assistant", "content": "ok"}, {"role": "user", "content": nudge}]
        assert build_unseen_output_nudge(SimpleNamespace(platform="telegram"), "See above.", turn)


def _response(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="test/model", usage=None)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        instance = AIAgent(
            session_id="unseen-output-test", api_key="test-key", base_url="https://example.invalid/v1",
            provider="openai-compat", model="test/model", max_iterations=5, quiet_mode=True,
            skip_context_files=True, skip_memory=True, platform="telegram",
        )
    instance._cached_system_prompt = "stable test prompt"
    instance._session_db = None
    instance.save_trajectories = False
    instance.compression_enabled = False
    instance._cleanup_task_resources = lambda *_a, **_kw: None
    instance._save_trajectory = lambda *_a, **_kw: None
    instance._handle_max_iterations = MagicMock(return_value="replacement summary")
    return instance


def _run(agent, monkeypatch, replies):
    calls = []

    def model_call(api_kwargs):
        calls.append(api_kwargs)
        return _response(replies[min(len(calls), len(replies)) - 1])

    agent._interruptible_api_call = model_call
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    with (
        patch("agent.unseen_output_stop._turn_called_tool", return_value=True),
        patch("hermes_cli.plugins.has_hook", return_value=False),
        patch("hermes_cli.plugins.invoke_hook", return_value=[]),
    ):
        return agent.run_conversation("which orders failed?"), calls


def test_pointing_reply_is_restated_and_only_the_restatement_is_kept(agent, monkeypatch):
    result, calls = _run(agent, monkeypatch, ["See above for the failed orders.", "Orders 1041 and 1042 failed."])
    assert len(calls) == 2
    assert result["final_response"] == "Orders 1041 and 1042 failed."
    assert [m["role"] for m in result["messages"]] == ["user", "assistant"]


def test_second_pointing_reply_is_delivered_as_is(agent, monkeypatch):
    result, calls = _run(agent, monkeypatch, ["See above.", "Still: see above."])
    assert len(calls) == 2  # one nudge per turn, never a loop
    assert result["final_response"] == "Still: see above."


def test_a_streamed_pointer_still_gets_the_nudge():  # streaming the pointer does not show what it points at
    ran_tool = [{"role": "user", "content": "q"}, {"role": "tool", "content": "x"}]
    streamed = SimpleNamespace(platform="telegram", _interim_content_was_streamed=lambda text: True)
    assert build_unseen_output_nudge(streamed, "see above", ran_tool)


def test_flagged_pair_left_mid_history_is_stripped_at_finalize():
    from agent.turn_finalizer import _drop_verification_continuation_scaffolding

    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "see above", "_unseen_output_synthetic": True},
        {"role": "user", "content": "restate", "_unseen_output_synthetic": True},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "content": "rows", "tool_call_id": "t1"},
        {"role": "assistant", "content": "Orders 1041 and 1042 failed."},
    ]
    _drop_verification_continuation_scaffolding(messages)
    assert not [m for m in messages if m.get("_unseen_output_synthetic")]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
