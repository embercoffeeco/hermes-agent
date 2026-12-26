"""Turn-end guard for chat platforms, where the user reads only the final message and never the
tool output behind it. A reply that points at output "above" points at nothing they can see
(Telegram, 2026-12-20: a bot answered "the last result above", the owner replied "I can't see it").
Nudge the model once to restate what it referenced; the stop gate keeps the original answer as the
fallback, so no reply is dropped.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional


# Chat surfaces that deliver only the assistant's text. Local surfaces (CLI, TUI, desktop) show
# tool output, so a pointer to it is fine there.
_CHAT_PLATFORMS = frozenset({
    "telegram", "discord", "whatsapp", "whatsapp_cloud", "slack", "signal", "mattermost", "matrix",
    "email", "sms", "bluebubbles",
})

# Pointers at earlier output, not prose that merely says "above" ("above $10", "above average").
_UNSEEN_REFERENCE = re.compile(
    r"\b(?:see|shown|listed|printed|returned|displayed|output|outputs|results?)\s+above\b"
    r"|\babove\s+(?:output|outputs|results?)\b"
    # An answer that states the content ("From the tool output, 42 rows"; "The last result is 42") is not a pointer.
    r"|\b(?:see|check|is|are)\s+(?:shown\s+)?in\s+the\s+tool\s+(?:output|results?)\b"
    r"|\b(?:see|check)\s+the\s+(?:tool\s+(?:output|results?)|last\s+result)\b",
    re.IGNORECASE,
)

UNSEEN_OUTPUT_NUDGE = (
    "[System note: the user sees only your final message. Tool output and earlier tool results are "
    "never shown to them. Your reply points at content they cannot see (for example \"see above\" or "
    "\"the last result\"). Write your final answer again so it states that content directly, then stop.]"
)


def refers_to_unseen_output(text: Any) -> bool:
    return isinstance(text, str) and bool(_UNSEEN_REFERENCE.search(text))


def _turn_called_tool(messages: Iterable[dict] | None) -> bool:
    """True when a tool result follows the latest genuine user message (this turn ran a tool); flagged
    nudges and durable recovery notes (stall continuation, acknowledgment) are not a boundary."""
    from agent.conversation_compression import _is_real_user_message  # lazy: import cycle via the stop gates

    for msg in reversed(list(messages or ())):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "tool":
            return True
        if role == "user" and _is_real_user_message(msg):
            return False
    return False


def build_unseen_output_nudge(agent: Any, final_response: Any, messages: Iterable[dict] | None) -> Optional[str]:
    """The nudge once per turn on a chat platform, when the answer points at unseen tool output."""
    if getattr(agent, "_unseen_output_nudges", 0):
        return None
    if str(getattr(agent, "platform", "") or "").lower() not in _CHAT_PLATFORMS:
        return None
    # A late-LSP note is a durable user-role row the scan stops at; it is only issued after this turn edited files.
    lsp_notes = getattr(agent, "_lsp_turn_end_notes", 0)
    ran_tool = (isinstance(lsp_notes, int) and lsp_notes > 0) or _turn_called_tool(messages)
    if not refers_to_unseen_output(final_response) or not ran_tool:
        return None
    return UNSEEN_OUTPUT_NUDGE
