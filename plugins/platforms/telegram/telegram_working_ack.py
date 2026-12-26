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
    """Record that reply text (send, edit or draft) went to ``chat_id`` now."""
    sent: dict[str, float] = adapter.__dict__.setdefault("_telegram_text_out_at", {})
    sent[_chat_key(chat_id)] = asyncio.get_running_loop().time()


def _wanted(adapter: Any, event: Any) -> bool:
    if not adapter._coerce_bool_extra("working_ack", True):
        return False
    source = getattr(event, "source", None)
    return (getattr(source, "chat_type", None) == "dm" and getattr(event, "message_type", None) == MessageType.TEXT
            and not getattr(event, "internal", False) and not getattr(event, "_heartbeat_session_id", None)
            and bool(getattr(source, "user_id", None)))


async def _ack_later(adapter: Any, event: Any, armed_at: float, delay: float) -> None:
    await asyncio.sleep(delay)
    chat_id = event.source.chat_id
    if adapter.__dict__.get("_telegram_text_out_at", {}).get(_chat_key(chat_id), float("-inf")) >= armed_at:
        return  # a reply is already on screen
    if chat_id in adapter._typing_paused or str(chat_id) in adapter._typing_paused:
        return  # an approval prompt is waiting on the user
    from gateway.platforms.base import _thread_metadata_for_event

    result = await adapter.send(chat_id, WORKING_ACK_TEXT, metadata=_thread_metadata_for_event(event))
    logger.info("[%s] working ack sent (success=%s)", adapter.name, getattr(result, "success", None))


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
