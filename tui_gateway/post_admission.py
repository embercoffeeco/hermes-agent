"""``post_gateway_admission`` for a Desktop or Conduit viewer's own typed message (#129958).

The gateway offers the hook to a local viewer's turn when its admitted row executes
(``gateway/run_inbound_hooks.py``). A Desktop or Conduit chat bound to this backend never takes that
path: ``prompt.submit`` runs the turn here. So the turn body offers it once, after the turn's scopes
are bound and before the model runs, only to a turn the client's own ``prompt.submit`` started
(``viewer_turn``; every synthesized caller leaves it False), with the same exclusions: no producer or relayed turn (a
``turn_author``, a typed ``display_kind``, a hosted submit), no command, no images, no finite ``-z``
prompt, and only a chat whose stored origin is a local session. The payload names that stored origin
and the row's gateway ``session_key``, the identity the gateway path passes, never anything a client
sent. A handled result's reply becomes the turn's reply; the model is not called. Fail-open: any
error runs the ordinary turn.

``persist``: ``prompt.submit`` already wrote the user's row (#111868). With ``"persist": True`` that row
stays, the reply is written after it, and both join the session's history. Without it the submit row
is deactivated, so neither reaches the transcript or the model's history; the deactivated row keeps
its text in the store, as the gateway path's admission record does.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

HOOK = "post_gateway_admission"


@contextlib.contextmanager
def _store(session: dict):
    """This session's store (None when unavailable), through the helpers as server.py binds them: the module
    originals have no ``_get_db`` (method_ctx.bind_module)."""
    from tui_gateway import server
    with server._session_db(session) as db, server._persistence_for(db) as persistence:
        yield persistence


def _origin(session: dict) -> Optional[tuple[str, dict]]:
    """``(gateway session_key, origin)`` from this session's stored row, when its origin is local."""
    with _store(session) as persistence:
        record = persistence.sessions.get(session["session_key"]) if persistence is not None else None
    origin = dict(getattr(record, "origin", None) or {})
    key = getattr(record, "session_key", None)
    if not key or origin.get("platform") != "local" or not origin.get("user_id"):
        return None
    return key, origin


def offer(session: dict, text: Any, *, viewer_turn: bool, display_kind: Optional[str], turn_author: Any,
          hosted: bool, images: list) -> Optional[dict]:
    """The first ``{"action": "handled"}`` result for this viewer's own message, else None. ``viewer_turn`` is the
    positive signal: only a client's own ``prompt.submit`` (or its queued envelope) sets it, so a synthesized turn
    (kanban, heartbeat, loop, goal, a workstream update, a wake-up) is never offered, whatever its text."""
    if viewer_turn is not True or display_kind or turn_author is not None or hosted or images:
        return None
    if not isinstance(text, str) or not text.strip() or text.lstrip().startswith("/"):
        return None
    try:
        from gateway.session_finite import finite_turn_required
        from hermes_cli.lifecycle import has_hook, invoke_hook
        # a /moa one-shot is the model's to run: its prior model is restored only after a model turn
        if finite_turn_required() or not has_hook(HOOK) or not session.get("session_key") \
                or "moa_one_shot_restore" in session:
            return None
        found = _origin(session)
        if found is None:
            return None
        key, origin = found
        results = invoke_hook(HOOK, session_key=key, platform="local", source=origin, message_id="", text=text)
    except Exception:
        logger.warning("%s failed; continuing with the agent turn", HOOK, exc_info=True)
        return None
    for result in results or ():
        if isinstance(result, dict) and result.get("action") == "handled":
            logger.info("%s: a plugin handled the desktop message for session %s", HOOK, session.get("session_key"))
            return result
    return None


def settle(session: dict, text: str, handled: dict) -> str:
    """Keep or retire the submit row per ``persist``; returns the reply text (may be empty).
    Fail-open: a failed write is logged and the reply is still shown."""
    reply = handled.get("reply")
    reply = reply if isinstance(reply, str) and reply.strip() else ""
    staged = session.pop("_submit_user_row", None)
    staged = staged if isinstance(staged, dict) else None  # this turn's row (an @-expansion may have rewritten it)
    try:
        from persistence.conversation.messages import NewMessage
        from tui_gateway import server
        with _store(session) as persistence:
            if persistence is None:
                return reply
            # the live session, after any compression rotation, as the ordinary turn writes it
            target = server._submit_row_owner_key(staged, session) if staged else server._submit_row_target_key(session)
            if handled.get("persist") is not True:
                if staged and isinstance(staged.get("_row_id"), int):  # a compaction may have cloned the row
                    live_id = persistence.messages.resolve_active_row_id(target, staged["_row_id"])
                    if live_id is not None:
                        persistence.messages.deactivate_message(target, live_id)
                return reply
            from agent.context_compressor import _DB_PERSISTED_MARKER
            if staged is not None and isinstance(staged.get("_row_id"), int):  # a compaction may have cloned it
                live_id = persistence.messages.resolve_active_row_id(target, staged["_row_id"])
                staged = {**staged, "_row_id": live_id} if live_id is not None else None  # archived: write it again
            if staged is None:  # no live row for this turn (a failed accept-time write, or archived): write it now
                staged = {"role": "user", "content": text, _DB_PERSISTED_MARKER: True,
                          "_row_id": persistence.messages.append(target, NewMessage(role="user", content=text))}
            entries = [staged]
            if reply:  # the row id marks it as already in history, so the next turn's adoption does not add it again
                row = persistence.messages.append(target, NewMessage(role="assistant", content=reply))
                entries.append({"role": "assistant", "content": reply, "_row_id": row, _DB_PERSISTED_MARKER: True})
        with session["history_lock"]:
            session["history"] = list(session.get("history") or []) + entries
            session["history_version"] = int(session.get("history_version", 0)) + 1
    except Exception:
        logger.warning("%s: the handled turn was not saved for %s", HOOK, session.get("session_key"), exc_info=True)
    return reply
