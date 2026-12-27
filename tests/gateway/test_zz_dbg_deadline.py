import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from plugins.platforms.telegram.adapter import _await_with_thread_deadline


@pytest.mark.asyncio
async def test_deadline_under_patched_sleep():
    async def _fake_sleep(*_a, **_k):
        return None

    coro = AsyncMock()()
    with patch("asyncio.sleep", new=AsyncMock(side_effect=_fake_sleep)):
        try:
            r = await _await_with_thread_deadline(coro, 15.0, label="dbg", dump_on_blocked_loop=False)
            print("DBG OK", r)
        except BaseException as e:
            print("DBG RAISED", type(e).__name__, e)
            raise
