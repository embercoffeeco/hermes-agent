"""One "On it." per direct-message turn that has sent no text by the deadline (Dec 2026 DM latency)."""

import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("telegram")

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import ProcessingOutcome, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from plugins.platforms.telegram import telegram_working_ack as ack
from plugins.platforms.telegram.adapter import TelegramAdapter


def _adapter(**extra):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="111:offline-test", extra=extra))
    adapter.send = AsyncMock()
    adapter._bot = AsyncMock()
    return adapter


def _event(chat_type="dm", message_type=MessageType.TEXT, internal=False):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type=chat_type, user_id="88")
    return MessageEvent(text="hello", message_type=message_type, source=source, internal=internal)


def _armed(adapter, event):
    return adapter.__dict__.get("_telegram_working_ack_tasks", {}).get(id(event))


async def _finish(task):
    """Wait for the ack task itself to end (sent, skipped or cancelled), never a fixed sleep."""
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)


@pytest.mark.asyncio
async def test_quiet_dm_turn_gets_one_ack():
    adapter, event = _adapter(), _event()
    ack.arm(adapter, event, delay=0.01)
    task = _armed(adapter, event)
    ack.arm(adapter, event, delay=0.01)  # same inbound message: still one
    assert _armed(adapter, event) is task
    await _finish(task)
    adapter.send.assert_awaited_once()
    assert adapter.send.await_args.args[:2] == ("42", "On it.")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["text_out", "approval_wait", "finished"])
async def test_no_ack(case):
    adapter, event = _adapter(), _event()
    ack.arm(adapter, event, delay=0.01)
    task = _armed(adapter, event)
    if case == "text_out":
        ack.note_text_out(adapter, "42")
    if case == "approval_wait":
        adapter.pause_typing_for_chat("42")
    if case == "finished":
        ack.disarm(adapter, event)
    await _finish(task)
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["flag_off", "group", "internal", "not_text"])
async def test_never_armed(case):
    adapter = _adapter(working_ack=False) if case == "flag_off" else _adapter()
    event = _event(chat_type="group" if case == "group" else "dm", internal=case == "internal",
                   message_type=MessageType.COMMAND if case == "not_text" else MessageType.TEXT)
    ack.arm(adapter, event, delay=0.01)
    assert _armed(adapter, event) is None


@pytest.mark.asyncio
async def test_a_skipped_draft_frame_does_not_count_as_text_out():
    from plugins.platforms.telegram.telegram_flood_window import send_draft

    adapter = _adapter()
    adapter._bot = AsyncMock()
    adapter._record_send_flood_cooldown("42", 30)  # inside the flood window: the frame is skipped
    result = await send_draft(adapter, "42", 1, "partial", None)
    assert (result.raw_response or {}).get("skipped")
    assert "_telegram_text_out_at" not in adapter.__dict__


@pytest.mark.asyncio
async def test_processing_hooks_arm_and_disarm():
    adapter, event = _adapter(), _event()
    await adapter.on_processing_start(event)
    task = adapter._telegram_working_ack_tasks[id(event)]
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    await asyncio.sleep(0)
    assert task.cancelled()
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_text_that_lands_while_the_ack_waits_for_the_send_lock_cancels_it():
    adapter, event = _adapter(), _event()
    take_lock, at_lock = adapter._chat_send_lock, asyncio.Event()

    def spy(chat_id):
        at_lock.set()  # the ack passed its first check and now asks for the lock
        return take_lock(chat_id)

    async with take_lock("42"):  # another reply is mid-send
        adapter._chat_send_lock = spy
        ack.arm(adapter, event, delay=0.01)
        task = _armed(adapter, event)
        await asyncio.wait_for(at_lock.wait(), timeout=2)
        ack.note_text_out(adapter, "42")  # a streamed draft lands meanwhile
    await _finish(task)
    adapter.send.assert_not_awaited()


@pytest.mark.parametrize("thread_id, override, profile", [(None, None, ""), ("1", None, ""), ("7", None, "harry"), ("7", "99", "")])
def test_ack_metadata_matches_core_thread_metadata(thread_id, override, profile):
    from gateway.platforms.base import _thread_metadata_for_event

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="88", thread_id=thread_id,
                           profile=profile or None)
    event = MessageEvent(text="hello", message_type=MessageType.TEXT, source=source, message_id="5",
                         reply_anchor_override=override)
    assert ack._ack_metadata(event) == _thread_metadata_for_event(event)


@pytest.mark.asyncio
@pytest.mark.parametrize("result, counts", [
    (SendResult(success=False, error="timed out", retryable=True), False),
    (SendResult(success=True, message_id="7"), True),
    (SendResult(success=False, error="timed out", raw_response={"delivery_uncertain": True}), True),
])
async def test_only_a_send_telegram_accepted_counts_as_text_out(result, counts):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="111:offline-test"))
    adapter._bot = AsyncMock()
    adapter._send_text_locked = AsyncMock(return_value=result)
    adapter._hold_chat_outbound_slot("42")  # reserving the slot is not text out
    assert "_telegram_text_out_at" not in adapter.__dict__
    await adapter.send("42", "the answer")
    assert ("_telegram_text_out_at" in adapter.__dict__) is counts
