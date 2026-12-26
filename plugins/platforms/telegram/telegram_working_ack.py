"""One short "On it." for a direct-message turn that has sent no text after 20 seconds.

Typing alone is easy to miss on a long run (the owner waited 7 to 17 minutes for a first message in
10 of 19 DMs, Dec 2026). Only a user's own text in a private chat arms it, once per inbound message,
and nothing goes out while an approval prompt has typing paused or once any reply text (a send, an
edit or a streamed draft) has reached the chat. ``platforms.telegram.extra.working_ack: false`` turns
it off.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from gateway.platforms.event import MessageType

logger = logging.getLogger(__name__)

WORKING_ACK_TEXT = "On it."
WORKING_ACK_AFTER_SECONDS = 20.0


def _chat_key(chat_id: Any) -> str:
    from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id

    return str(normalize_telegram_chat_id(chat_id))


def note_text_out(adapter: Any, chat_id: Any) -> None:
    """Record that reply text (send, edit or draft) reached ``chat_id`` now; call it only once Telegram accepted it."""
    sent: dict[str, float] = adapter.__dict__.setdefault("_telegram_text_out_at", {})
    sent[_chat_key(chat_id)] = asyncio.get_running_loop().time()


def _wanted(adapter: Any, event: Any) -> bool:
    if not adapter._coerce_bool_extra("working_ack", True):
        return False
    source = getattr(event, "source", None)
    return (getattr(source, "chat_type", None) == "dm" and getattr(event, "message_type", None) == MessageType.TEXT
            and not getattr(event, "internal", False) and not getattr(event, "_heartbeat_session_id", None)
            and bool(getattr(source, "user_id", None)))


def _still_due(adapter: Any, chat_id: Any, armed_at: float) -> bool:
    if not adapter._bot:
        return False  # disconnected: never hold the send lock across the reconnect wait
    if adapter.__dict__.get("_telegram_text_out_at", {}).get(_chat_key(chat_id), float("-inf")) >= armed_at:
        return False  # a reply is already on screen
    # An approval prompt is waiting on the user.
    return chat_id not in adapter._typing_paused and str(chat_id) not in adapter._typing_paused


def _ack_metadata(event: Any) -> dict | None:
    """Thread and reply metadata for a DM ack, as core's ``_thread_metadata_for_event`` builds it (not a plugin API)."""
    source = event.source
    thread_id = getattr(source, "thread_id", None)
    if thread_id is None:
        return None
    metadata: dict[str, Any] = {"thread_id": thread_id, "telegram_dm_topic_reply_fallback": True}
    if str(thread_id) not in {"", "1"}:
        metadata["direct_messages_topic_id"] = str(thread_id)
    anchor = getattr(event, "reply_anchor_override", None)
    if anchor is None:
        anchor = getattr(event, "message_id", None) or getattr(event, "reply_to_message_id", None)
    anchor = anchor or getattr(source, "message_id", None)
    if anchor is not None:
        metadata["telegram_reply_to_message_id"] = str(anchor)
    profile = str(getattr(source, "profile", None) or "").strip()
    if profile:
        metadata["hermes_profile"] = profile
    return metadata


async def _ack_later(adapter: Any, event: Any, armed_at: float, delay: float) -> None:
    await asyncio.sleep(delay)
    chat_id = event.source.chat_id
    if not _still_due(adapter, chat_id, armed_at):
        return
    # Checked again under the chat's send lock (reentrant, so send() takes it again): a draft may land while we wait.
    async with adapter._chat_send_lock(chat_id):
        if not _still_due(adapter, chat_id, armed_at):
            return
        result = await adapter.send(chat_id, WORKING_ACK_TEXT, metadata=_ack_metadata(event))
    logger.info("[%s] working ack sent (success=%s)", adapter.name, getattr(result, "success", None))


def note_if_delivered(adapter: Any, chat_id: Any, result: Any) -> None:
    """``note_text_out`` for a send or edit that landed, or may have (a timed-out receipt can still be on screen)."""
    raw = getattr(result, "raw_response", None)
    raw = raw if isinstance(raw, dict) else {}
    if raw.get("skipped"):
        return
    if getattr(result, "success", False) or raw.get("delivery_uncertain") or raw.get("delivered_message_ids"):
        note_text_out(adapter, chat_id)


def arm(adapter: Any, event: Any, delay: float = WORKING_ACK_AFTER_SECONDS) -> None:
    """Schedule the ack for this inbound message; ``disarm`` cancels it when the turn ends."""
    if not _wanted(adapter, event):
        return
    tasks: dict[int, asyncio.Task] = adapter.__dict__.setdefault("_telegram_working_ack_tasks", {})
    if id(event) in tasks:
        return  # one per inbound message
    task = asyncio.get_running_loop().create_task(
        _ack_later(adapter, event, asyncio.get_running_loop().time(), delay), name="telegram-working-ack")
    tasks[id(event)] = task
    task.add_done_callback(lambda _t, key=id(event): tasks.pop(key, None))


def disarm(adapter: Any, event: Any) -> None:
    task = adapter.__dict__.get("_telegram_working_ack_tasks", {}).pop(id(event), None)
    if task is not None and not task.done():
        task.cancel()
