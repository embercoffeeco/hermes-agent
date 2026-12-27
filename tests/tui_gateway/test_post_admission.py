"""``post_gateway_admission`` on the Desktop / Conduit prompt path (``prompt.submit`` -> ``_run_prompt_submit``).

Drives the real turn body with a model that must never run, the real plugin dispatch (the callback
registered on the active home's plugin manager, as ``ctx.register_hook`` stores it), and a store fake
that holds this session's row: its gateway ``session_key`` and stored local origin.
"""

import contextlib
import threading
from types import SimpleNamespace

import pytest

from tests.tui_gateway.test_auto_continue import _session, marker_home, turn_env
from tui_gateway import post_admission, server

HOOK = "post_gateway_admission"
ORIGIN = {"platform": "local", "chat_id": "sid-1", "chat_type": "dm", "user_id": "uid:501"}
GATEWAY_KEY = "agent:main:local:dm:sid-1"


class _Store:
    def __init__(self, origin=ORIGIN):
        self.origin, self.appended, self.deactivated, self.clones = origin, [], [], {}
        self.sessions = SimpleNamespace(get=lambda key: SimpleNamespace(origin=self.origin, session_key=GATEWAY_KEY)
                                        if key == "session-key" else None)
        self.messages = SimpleNamespace(
            append=lambda key, message: self.appended.append((key, message.role, message.content)) or 99,
            deactivate_message=lambda key, row: self.deactivated.append((key, row)) or True,
            resolve_active_row_id=lambda key, row: self.clones.get(row, row))


@pytest.fixture(autouse=True)
def _no_darwin_sidecar_scan(monkeypatch):
    """macOS only: the store's sidecar scan waits on a helper thread, which turn_env's inline Thread runs
    synchronously, so it never returns. The scan finds nothing in a fresh test home anyway."""
    monkeypatch.setattr("persistence.sqlite._state.darwinfds.scan_sidecar_holders", lambda *a, **k: [])


@pytest.fixture()
def store(monkeypatch):
    s = _Store()
    import contextlib
    monkeypatch.setattr(post_admission, "_store", lambda session: contextlib.nullcontext(s))
    return s


@pytest.fixture()
def hook(monkeypatch):
    from hermes_cli.plugins import get_plugin_manager
    seen, answer = [], {"value": {"action": "handled", "reply": "#239 Sample row: dropped.", "persist": True}}
    manager = get_plugin_manager()
    manager._discovered = True
    monkeypatch.setitem(manager._hooks, HOOK, [lambda **kw: seen.append(kw) or answer["value"]])
    return SimpleNamespace(seen=seen, answer=answer)


def _run(monkeypatch, text="239 drop", viewer_turn=True, staged=True, extra=None, **kwargs):
    frames, calls = [], []
    monkeypatch.setattr(server, "write_json", lambda frame: frames.append(frame) or True)
    monkeypatch.setattr(server, "_start_usage_ticker", lambda *a: (threading.Event(), SimpleNamespace(join=lambda: None)))

    def model(message, **_kw):
        calls.append(message)
        return {"final_response": "model answer", "messages": []}
    agent = SimpleNamespace(session_id="session-key", clear_interrupt=lambda: None, run_conversation=model)
    session = _session(agent=agent, running=True, **(extra or {}))
    if staged:
        session["_submit_user_row"] = {"role": "user", "content": text, "_row_id": 7}
    server._run_prompt_submit("request", "session", session, text, viewer_turn=viewer_turn, **kwargs)
    finals = [f["params"]["payload"] for f in frames if (f.get("params") or {}).get("type") == "message.complete"]
    return session, calls, finals


def test_a_handled_viewer_message_is_the_reply_and_the_model_never_runs(turn_env, store, hook, monkeypatch):
    session, calls, finals = _run(monkeypatch)
    assert calls == [] and [(p["text"], p["status"]) for p in finals] == [("#239 Sample row: dropped.", "complete")]
    (offered,) = hook.seen  # offered once, with the stored gateway identity, never the desktop source
    assert offered["session_key"] == GATEWAY_KEY and offered["platform"] == "local" and offered["source"] == ORIGIN
    assert offered["text"] == "239 drop"
    assert store.appended == [("session-key", "assistant", "#239 Sample row: dropped.")] and store.deactivated == []
    assert [(m["content"], m.get("_row_id")) for m in session["history"]] == [
        ("239 drop", 7), ("#239 Sample row: dropped.", 99)]  # row ids: the next turn's adoption will not re-add them
    assert "_submit_user_row" not in session and session["running"] is False


def test_without_persist_the_submit_row_is_retired_and_history_is_untouched(turn_env, store, hook, monkeypatch):
    hook.answer["value"] = {"action": "handled", "reply": "ok"}
    session, calls, finals = _run(monkeypatch)
    assert calls == [] and finals[0]["text"] == "ok"
    assert store.deactivated == [("session-key", 7)] and store.appended == [] and session["history"] == []


@pytest.mark.parametrize("case", ["relayed", "hidden", "hosted", "command", "images", "not_local", "unhandled", "moa"])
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
    elif case == "moa":
        kwargs["extra"] = {"moa_one_shot_restore": {}}
    monkeypatch.setattr(server, "_route_turn_images", lambda agent, prompt, images: prompt)
    _, calls, finals = _run(monkeypatch, text, **kwargs)
    assert calls == [text] and finals and finals[0]["text"] == "model answer"
    if case in ("relayed", "hidden", "hosted", "command", "images", "moa"):
        assert hook.seen == []


@pytest.mark.parametrize("handled", [False, True])
def test_a_goal_reply_turn_completes_once_without_an_error_frame(turn_env, store, hook, monkeypatch, handled):
    """``goal_reply`` reaches the turn body through a closure; rebinding it there made it a local, so an
    unhandled turn raised UnboundLocalError at the goal follow-up and every message failed."""
    if not handled:
        hook.answer["value"] = None
    frames = []
    monkeypatch.setattr(server, "write_json", lambda frame: frames.append(frame) or True)
    monkeypatch.setattr(server, "_start_usage_ticker", lambda *a: (threading.Event(), SimpleNamespace(join=lambda: None)))
    agent = SimpleNamespace(session_id="session-key", clear_interrupt=lambda: None,
                            run_conversation=lambda message, **_kw: {"final_response": "model answer", "messages": []})
    session = _session(agent=agent, running=True)
    session["_submit_user_row"] = {"role": "user", "content": "239 drop", "_row_id": 7}
    server._run_prompt_submit("request", "session", session, "239 drop", viewer_turn=True, goal_reply="239 drop")
    kinds = [(f.get("params") or {}).get("type") for f in frames]
    assert kinds.count("message.complete") == 1
    assert "error" not in kinds


def test_a_failing_hook_runs_the_model(turn_env, store, monkeypatch):
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    manager._discovered = True

    def boom(**_kw):
        raise RuntimeError("plugin bug")
    monkeypatch.setitem(manager._hooks, HOOK, [boom])
    _, calls, finals = _run(monkeypatch)
    assert calls == ["239 drop"] and finals[0]["text"] == "model answer"


@pytest.mark.parametrize("text", ["235 drop", "Work update from your workstreams: 235 drop"])
def test_a_synthesized_turn_is_never_offered_whatever_its_text(turn_env, store, hook, monkeypatch, text):
    """A workstream update, kanban, heartbeat, loop or goal turn calls _run_prompt_submit with no
    viewer_turn: only the client's own prompt.submit sets it."""
    _, calls, finals = _run(monkeypatch, text, viewer_turn=False)
    assert hook.seen == [] and calls == [text] and finals[0]["text"] == "model answer"


def test_only_the_client_prompt_submit_dispatch_marks_a_viewer_turn(monkeypatch):
    seen = []  # method bodies run on server.py's globals (method_ctx.bind_module)
    monkeypatch.setattr(server, "_wait_agent_for_prompt", lambda *a: None)
    monkeypatch.setattr(server, "_run_prompt_submit", lambda *a, **kw: seen.append(kw["viewer_turn"]))
    session = {"history_lock": threading.Lock(), "running": True}
    for author, kind, hosted in ((None, None, None), ({"id": "bot:x"}, None, None), (None, "hidden", None),
                                 (None, None, lambda r: None)):
        server._run_after_agent_ready("r", "s", session, "235 drop", kind, None, hosted, author)
    assert seen == [True, False, False, False]


def test_a_queued_envelope_keeps_the_mark_only_while_it_is_all_the_viewer_s_text():
    from tui_gateway.session_auto_continue import _enqueue_prompt
    session = {"history_lock": threading.Lock()}
    head = _enqueue_prompt(session, "235 drop", None, viewer=True)
    assert head["_viewer_turn"] is True
    _enqueue_prompt(session, "339 tomorrow", None, viewer=True)
    assert session["queued_prompt"]["_viewer_turn"] is True  # merged viewer texts stay his
    _enqueue_prompt(session, "Work update from your workstreams", None)  # a synthesized text merges in
    assert "_viewer_turn" not in session["queued_prompt"]
    assert "_viewer_turn" not in _enqueue_prompt({"history_lock": threading.Lock()}, "235 drop", None)


def test_a_queued_turn_with_no_saved_row_gets_its_user_row_written(turn_env, store, hook, monkeypatch):
    session, calls, _ = _run(monkeypatch, staged=False)
    assert calls == [] and [a[1] for a in store.appended] == ["user", "assistant"]
    assert [m["role"] for m in session["history"]] == ["user", "assistant"]


def test_voice_mode_speaks_the_handled_reply(turn_env, store, hook, monkeypatch):
    spoken = []
    monkeypatch.setattr(server, "_tts_stream_begin", lambda: SimpleNamespace(put=spoken.append))
    _run(monkeypatch)
    assert spoken[0] == "#239 Sample row: dropped." and spoken[-1] is None


def test_the_store_is_reached_through_the_server_bound_helpers(store, hook, monkeypatch):
    """The live check found it: the session_workdir originals have no _get_db until server.py binds them, so an
    import of those failed open on every tap. Only the store handle is faked here; the helpers are the real ones."""
    monkeypatch.undo()  # drop the _store fake: the real helpers run
    hook2 = []
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    manager._discovered = True
    monkeypatch.setitem(manager._hooks, HOOK, [lambda **kw: hook2.append(kw) or {"action": "handled", "reply": "ok"}])
    monkeypatch.setattr(server, "_get_db", lambda: store)
    monkeypatch.setattr(server, "_is_handle", lambda db: db is store)
    session = {"session_key": "session-key", "history": [], "history_lock": threading.Lock()}
    handled = post_admission.offer(session, "239 drop", viewer_turn=True, display_kind=None, turn_author=None,
                                   hosted=False, images=[])
    assert handled == {"action": "handled", "reply": "ok"} and hook2[0]["session_key"] == GATEWAY_KEY


def test_without_persist_the_live_clone_of_the_submit_row_is_retired(turn_env, store, hook, monkeypatch):
    hook.answer["value"] = {"action": "handled", "reply": "ok"}
    store.clones[7] = 15  # another writer's compaction cloned row 7 as 15 and archived 7
    _run(monkeypatch)
    assert store.deactivated == [("session-key", 15)]


@pytest.mark.parametrize("replaced", [True, False])
def test_a_drained_viewer_envelope_is_offered_only_with_its_row_slotted(monkeypatch, replaced):
    seen = []
    monkeypatch.setattr(server, "_run_prompt_submit", lambda *a, **kw: seen.append(kw.get("viewer_turn")) or True)
    monkeypatch.setattr(server, "_replace_queued_user_row_for_turn",
                        lambda session, envelope, is_dispatching=False: {"_row_id": 3} if replaced else None)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda session: False)
    session = _session(running=False, queued_prompt={"text": "235 drop", "transport": None, "_viewer_turn": True})
    server._drain_queued_prompt("r", "sid", session)
    assert seen == [True if replaced else None]


def test_a_bot_chat_silence_marker_is_never_spoken(turn_env, store, hook, monkeypatch):
    spoken = []
    hook.answer["value"] = {"action": "handled", "reply": "NO_REPLY", "persist": True}
    monkeypatch.setattr(server, "_tts_stream_begin", lambda: SimpleNamespace(put=spoken.append))
    monkeypatch.setattr(server, "_is_bot_mode_session", lambda session: True)
    _run(monkeypatch)
    assert spoken == [None]  # only the end-of-text sentinel


def test_a_persisted_turn_carries_the_live_clone_id(turn_env, store, hook, monkeypatch):
    store.clones[7] = 15
    session, _, _ = _run(monkeypatch)
    assert session["history"][0]["_row_id"] == 15


def test_a_persisted_turn_whose_row_was_archived_writes_it_again(turn_env, store, hook, monkeypatch):
    store.clones[7] = None  # a compaction archived row 7 with no live copy
    session, _, _ = _run(monkeypatch)
    assert [a[1] for a in store.appended] == ["user", "assistant"] and session["history"][0]["_row_id"] == 99
