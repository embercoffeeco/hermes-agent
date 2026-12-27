"""``post_gateway_admission`` on the Desktop / Conduit prompt path (``prompt.submit`` -> ``_run_prompt_submit``).

Drives the real turn body with a model that must never run, the real plugin dispatch (the callback
registered on the active home's plugin manager, as ``ctx.register_hook`` stores it), and a store fake
that holds this session's row: its gateway ``session_key`` and stored local origin.
"""

import threading
from types import SimpleNamespace

import pytest

import tui_gateway.session_workdir as workdir
import tui_gateway.store_handles as handles
from tests.tui_gateway.test_auto_continue import _session, marker_home, turn_env
from tui_gateway import server

HOOK = "post_gateway_admission"
ORIGIN = {"platform": "local", "chat_id": "sid-1", "chat_type": "dm", "user_id": "uid:501"}
GATEWAY_KEY = "agent:main:local:dm:sid-1"


class _Store:
    def __init__(self, origin=ORIGIN):
        self.origin, self.appended, self.deactivated = origin, [], []
        self.sessions = SimpleNamespace(get=lambda key: SimpleNamespace(origin=self.origin, session_key=GATEWAY_KEY)
                                        if key == "session-key" else None)
        self.messages = SimpleNamespace(
            append=lambda key, message: self.appended.append((key, message.role, message.content)) or 99,
            deactivate_message=lambda key, row: self.deactivated.append((key, row)) or True)


@pytest.fixture()
def store(monkeypatch):
    s = _Store()
    import contextlib
    monkeypatch.setattr(workdir, "_session_db", lambda session: contextlib.nullcontext(object()))
    monkeypatch.setattr(handles, "_persistence_for", lambda db: contextlib.nullcontext(s))
    return s


@pytest.fixture()
def hook(monkeypatch):
    from hermes_cli.plugins import get_plugin_manager
    seen, answer = [], {"value": {"action": "handled", "reply": "#239 Sample row: dropped.", "persist": True}}
    manager = get_plugin_manager()
    manager._discovered = True
    monkeypatch.setitem(manager._hooks, HOOK, [lambda **kw: seen.append(kw) or answer["value"]])
    return SimpleNamespace(seen=seen, answer=answer)


def _run(monkeypatch, text="239 drop", **kwargs):
    frames, calls = [], []
    monkeypatch.setattr(server, "write_json", lambda frame: frames.append(frame) or True)
    monkeypatch.setattr(server, "_start_usage_ticker", lambda *a: (threading.Event(), SimpleNamespace(join=lambda: None)))

    def model(message, **_kw):
        calls.append(message)
        return {"final_response": "model answer", "messages": []}
    agent = SimpleNamespace(session_id="session-key", clear_interrupt=lambda: None, run_conversation=model)
    session = _session(agent=agent, running=True)
    session["_submit_user_row"] = {"role": "user", "content": text, "_row_id": 7}
    server._run_prompt_submit("request", "session", session, text, **kwargs)
    finals = [f["params"]["payload"] for f in frames if (f.get("params") or {}).get("type") == "message.complete"]
    return session, calls, finals


def test_a_handled_viewer_message_is_the_reply_and_the_model_never_runs(turn_env, store, hook, monkeypatch):
    session, calls, finals = _run(monkeypatch)
    assert calls == [] and [(p["text"], p["status"]) for p in finals] == [("#239 Sample row: dropped.", "complete")]
    (offered,) = hook.seen  # offered once, with the stored gateway identity, never the desktop source
    assert offered["session_key"] == GATEWAY_KEY and offered["platform"] == "local" and offered["source"] == ORIGIN
    assert offered["text"] == "239 drop"
    assert store.appended == [("session-key", "assistant", "#239 Sample row: dropped.")] and store.deactivated == []
    assert [m["content"] for m in session["history"]] == ["239 drop", "#239 Sample row: dropped."]
    assert "_submit_user_row" not in session and session["running"] is False


def test_without_persist_the_submit_row_is_retired_and_history_is_untouched(turn_env, store, hook, monkeypatch):
    hook.answer["value"] = {"action": "handled", "reply": "ok"}
    session, calls, finals = _run(monkeypatch)
    assert calls == [] and finals[0]["text"] == "ok"
    assert store.deactivated == [("session-key", 7)] and store.appended == [] and session["history"] == []


@pytest.mark.parametrize("case", ["relayed", "hidden", "hosted", "command", "images", "not_local", "unhandled"])
def test_excluded_turns_run_the_model(turn_env, store, hook, monkeypatch, case):
    kwargs, text = {}, "239 drop"
    if case == "relayed":
        kwargs["turn_author"] = {"id": "bot:cron", "kind": "bot"}
    elif case == "hidden":
        kwargs["display_kind"] = "hidden"
    elif case == "hosted":
        kwargs["terminal_callback"] = lambda receipt: None
    elif case == "command":
        text = "/status"
    elif case == "images":
        kwargs["image_paths"] = []
        monkeypatch.setattr(server, "_admit_prompt_turn", lambda *a, **k: (["img.png"], a[1]["agent"]))
    elif case == "not_local":
        store.origin = {**ORIGIN, "platform": "telegram"}
    elif case == "unhandled":
        hook.answer["value"] = None
    monkeypatch.setattr(server, "_route_turn_images", lambda agent, prompt, images: prompt)
    _, calls, finals = _run(monkeypatch, text, **kwargs)
    assert calls == [text] and finals and finals[0]["text"] == "model answer"
    if case in ("relayed", "hidden", "hosted", "command", "images"):
        assert hook.seen == []


def test_a_failing_hook_runs_the_model(turn_env, store, monkeypatch):
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    manager._discovered = True

    def boom(**_kw):
        raise RuntimeError("plugin bug")
    monkeypatch.setitem(manager._hooks, HOOK, [boom])
    _, calls, finals = _run(monkeypatch)
    assert calls == ["239 drop"] and finals[0]["text"] == "model answer"
