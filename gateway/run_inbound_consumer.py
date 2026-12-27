"""``post_gateway_admission``: let a plugin consume an admitted inbound message (#129958).

``GatewayInboundMixin._handle_message`` fires it once per non-internal message that survived
authorization, bot admission, pause/drain, pending-reply intercepts, the running-session lane and
idle slash-command dispatch, inside the claimed session slot. It runs under the message's ROUTED
profile scope: the receiving bot's handler binds the transport home (auth reads its ``.env``), which
differs from the runtime home when that bot serves a chat for another profile.

Fail-open: a callback that raises, times out or returns anything other than
``{"action": "handled"}`` is logged/ignored and the message proceeds to the agent, so one buggy
plugin can never blackhole a profile's traffic. The payload is a plain snapshot, never live
runner/session-store handles.

A local viewer's own message (Desktop / Conduit Bot Chat) is offered when its admitted row executes
(``GatewayInboundHooksMixin._hm_post_admission_consume``). Its consumed message and reply are written
to the transcript (the model's history) only when the result says ``"persist": True``. ``persist`` governs
only the transcript: the admission record (``session_admissions.payload_json``) keeps the raw input, as it
does for every local message, since local input is committed before it executes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)

POST_ADMISSION_HOOK = "post_gateway_admission"


def _routed_scope(runner: Any, source: Any):
    if not getattr(getattr(runner, "config", None), "multiplex_profiles", False):
        return contextlib.nullcontext()
    from gateway.run import _async_profile_runtime_scope
    return _async_profile_runtime_scope(runner._resolve_profile_home_for_source(source))


async def run_post_admission_hook(
    runner: Any, event: Any, source: Any, session_key: str
) -> tuple[bool, Optional[str]]:
    """Return ``(handled, reply)``; ``handled=False`` means run the ordinary agent turn."""
    handled = await post_admission_result(runner, event, source, session_key)
    if handled is None:
        return False, None
    reply = handled.get("reply")
    return True, reply if isinstance(reply, str) and reply.strip() else None


async def post_admission_result(runner: Any, event: Any, source: Any, session_key: str) -> Optional[dict]:
    """The first ``{"action": "handled", ...}`` result a plugin returned, else None (fail-open).

    The result's optional ``"persist": True`` lets a local session keep the consumed message and its
    reply in the transcript (``_hm_record_consumed_local_turn``); without it neither reaches the
    transcript or the model's history. The admission record still holds the raw input, as for every
    local message (it is committed before the row executes)."""
    try:
        async with _routed_scope(runner, source):
            from hermes_cli.lifecycle import ainvoke_hook, has_hook
            if not has_hook(POST_ADMISSION_HOOK):
                return None
            results = await ainvoke_hook(
                POST_ADMISSION_HOOK, session_key=session_key,
                platform=source.platform.value if source.platform else "",
                source=source.to_dict(), message_id=event.message_id, text=event.text or "",
            )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("%s failed; continuing with the agent turn", POST_ADMISSION_HOOK, exc_info=True)
        return None
    for result in results:
        if isinstance(result, dict) and result.get("action") == "handled":
            logger.info("%s: a plugin handled the message for session %s", POST_ADMISSION_HOOK, session_key)
            return result
    return None
