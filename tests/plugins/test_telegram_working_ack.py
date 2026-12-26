"""One "On it." per direct-message turn that has sent no text by the deadline (Dec 2026 DM latency)."""

import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("telegram")

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import ProcessingOutcome
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from plugins.platforms.telegram import telegram_working_ack as ack
from plugins.platforms.telegram.adapter import TelegramAdapter


def _adapter(**extra):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="111:offline-test", extra=extra))
    adapter.send = AsyncMock()
    return adapter


def _event(chat_type="dm", message_type=MessageType.TEXT, internal=False):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type=chat_type, user_id="88")
    return MessageEvent(text="hello", message_type=message_type, source=source, internal=internal)


async def _settle():
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_quiet_dm_turn_gets_one_ack():
    adapter, event = _adapter(), _event()
    ack.arm(adapter, event, delay=0.01)
    ack.arm(adapter, event, delay=0.01)  # same inbound message: still one
    await _settle()
    adapter.send.assert_awaited_once()
    assert adapter.send.await_args.args[:2] == ("42", "On it.")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["text_out", "approval_wait", "flag_off", "group", "internal", "not_text", "finished"])
async def test_no_ack(case):
    adapter = _adapter(working_ack=False) if case == "flag_off" else _adapter()
    event = _event(chat_type="group" if case == "group" else "dm", internal=case == "internal",
                   message_type=MessageType.COMMAND if case == "not_text" else MessageType.TEXT)
    ack.arm(adapter, event, delay=0.01)
    if case == "text_out":
        ack.note_text_out(adapter, "42")
    if case == "approval_wait":
        adapter.pause_typing_for_chat("42")
    if case == "finished":
        ack.disarm(adapter, event)
    await _settle()
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_processing_hooks_arm_and_disarm():
    adapter, event = _adapter(), _event()
    await adapter.on_processing_start(event)
    task = adapter._telegram_working_ack_tasks[id(event)]
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    await asyncio.sleep(0)
    assert task.cancelled()
    adapter.send.assert_not_awaited()
