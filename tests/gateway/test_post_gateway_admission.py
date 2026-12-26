"""``post_gateway_admission``: a fail-open plugin hook that may consume an admitted message (#129958).

Drives the real ``GatewayRunner._handle_message`` pipeline and the real plugin dispatch: callbacks
are registered on the per-home ``PluginManager`` exactly as ``ctx.register_hook`` stores them.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import _profile_runtime_scope
from gateway.session import SessionSource
from hermes_constants import get_hermes_home
from tests.fixtures.storage_holder import raw_holder

HOOK = "post_gateway_admission"


def _register(callback) -> None:
    """Register *callback* on the ACTIVE home's plugin manager (what a loaded plugin does)."""
    from hermes_cli.plugins import get_plugin_manager

    manager = get_plugin_manager()
    manager._discovered = True  # no on-disk plugins in the test home; skip discovery
    manager._hooks.setdefault(HOOK, []).append(callback)


def _runner(*, multiplex=False):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.WHATSAPP: PlatformConfig(enabled=True)}, multiplex_profiles=multiplex,
    )
    adapter = SimpleNamespace(send=AsyncMock())
    runner.adapters = {Platform.WHATSAPP: adapter}
    runner.pairing_store = MagicMock()
    runner.session_store = MagicMock()
    runner._is_user_authorized_for_source = lambda _s: True
    runner._admit_bot_message_for_source = lambda _s: True
    runner._delivery_adapter_for = lambda _s: adapter
    runner._intake_adapter_for = lambda _s: adapter
    runner._rescue_orphaned_overflow = lambda _k, _a: None
    runner._enqueue_fifo = MagicMock()
    runner._handle_message_with_agent = AsyncMock(return_value="agent-ok")
    runner._run_post_turn_hooks = AsyncMock()
    return runner


def _event(text="queue my report", profile=None):
    source = SessionSource(
        platform=Platform.WHATSAPP, user_id="15551234567@s.whatsapp.net",
        chat_id="15551234567@s.whatsapp.net", user_name="tester", chat_type="dm", profile=profile,
    )
    return MessageEvent(text=text, message_id="m1", source=source)


@pytest.fixture(autouse=True)
def _allow_all(monkeypatch):
    for key in ("WHATSAPP_ALLOWED_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "*")


@pytest.mark.asyncio
async def test_handled_consumes_the_turn_and_its_reply_is_delivered():
    seen = []

    def consume(**kwargs):
        seen.append(kwargs)
        return {"action": "handled", "reply": "Queued - I'll follow up."}

    _register(consume)
    runner = _runner()

    assert await runner._handle_message(_event()) == "Queued - I'll follow up."
    # The session slot is released on the consume path: the next message is admitted, not queued.
    assert await runner._handle_message(_event("another")) == "Queued - I'll follow up."
    runner._handle_message_with_agent.assert_not_awaited()
    # Snapshot-only payload: message + routing facts, never live runner/store handles.
    first = seen[0]
    assert first["text"] == "queue my report" and first["message_id"] == "m1"
    assert first["platform"] == "whatsapp"
    assert first["source"]["chat_id"] == "15551234567@s.whatsapp.net" and first["session_key"]
    assert "gateway" not in first and "session_store" not in first


@pytest.mark.asyncio
async def test_a_raising_consumer_fails_open_and_the_message_reaches_the_agent():
    def broken(**_kwargs):
        raise RuntimeError("plugin bug")

    _register(broken)
    runner = _runner()

    assert await runner._handle_message(_event()) == "agent-ok"
    # Every following message on the profile keeps flowing too.
    assert await runner._handle_message(_event("second")) == "agent-ok"
    assert runner._handle_message_with_agent.await_count == 2


@pytest.mark.asyncio
async def test_consumer_fires_in_the_routed_profile_scope_only(tmp_path):
    launch, routed = tmp_path / "launch", tmp_path / "profiles" / "beta"
    launch.mkdir()
    routed.mkdir(parents=True)
    fired = []

    with _profile_runtime_scope(launch):
        _register(lambda **_k: fired.append(("launch", get_hermes_home())))
    with _profile_runtime_scope(routed):
        _register(lambda **_k: fired.append(("beta", get_hermes_home())) or {"action": "handled"})

    runner = _runner(multiplex=True)
    runner._resolve_profile_home_for_source = lambda _source: routed
    # The receiving bot's handler binds ITS home (auth reads its .env); this chat routes to beta.
    with _profile_runtime_scope(launch):
        assert await runner._handle_message(_event(profile="beta")) is None
        assert get_hermes_home() == launch  # scope restored after the hook

    assert fired == [("beta", routed)]
    runner._handle_message_with_agent.assert_not_awaited()


@pytest.mark.asyncio
async def test_under_an_authority_the_hook_fires_once_at_ingress_never_at_execution(monkeypatch):
    """A consumed message is never committed, and an admitted row's execution (first run or
    restart replay) never offers the same message to the plugin again."""
    import gateway.session_authorities as authorities
    import gateway.session_ingress as ingress

    fired = []
    _register(lambda **kwargs: fired.append(kwargs["text"]) or (
        {"action": "handled", "reply": "consumed"} if kwargs["text"] == "eat me" else None))
    runner = _runner()
    admitted = []

    async def _admit(_authority, event):
        admitted.append(event.text)
        return "admitted"

    monkeypatch.setattr(authorities, "active_authority", lambda _runner: SimpleNamespace(route_epoch=lambda _route: 0))
    monkeypatch.setattr(ingress, "admit_message", _admit)

    assert await runner._handle_message(_event("eat me")) == "consumed"
    assert await runner._handle_message(_event("keep me")) == "admitted"
    assert admitted == ["keep me"] and fired == ["eat me", "keep me"]

    token = ingress.executing_admission.set(True)
    try:
        assert await runner._handle_message(_event("keep me")) == "agent-ok"
    finally:
        ingress.executing_admission.reset(token)
    assert fired == ["eat me", "keep me"]


@pytest.mark.asyncio
async def test_webhook_deliveries_fire_the_hook_once_per_admission_never_on_a_provider_retry():
    """Webhook/relay traffic enters through ``webhook_ingress.admit_producer``, not
    ``_handle_message``: plugins still see each delivery once, a consumed one is never committed
    (its reply goes to the route's destination), and a provider retry of a committed delivery
    is not offered again."""
    import hashlib
    import hmac
    import json

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.platforms.webhook import WebhookAdapter
    from tests.gateway.fixtures.webhook_route_authority import mount_authority

    fired = []
    _register(lambda **kwargs: fired.append(kwargs["message_id"]) or (
        {"action": "handled", "reply": "plugin took it"} if "eat" in kwargs["text"] else None))
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"secret": "owned-secret", "routes": {
        "fixture": {"prompt": "{text}"}}}))
    sent = []

    async def _sink(delivery, chat_id, content):
        sent.append(content)

    adapter._deliver_to = _sink
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)

    async def _post(client, text, delivery_id):
        body = json.dumps({"text": text}).encode()
        signature = "sha256=" + hmac.new(b"owned-secret", body, hashlib.sha256).hexdigest()
        return await client.post("/webhooks/fixture", data=body, headers={
            "X-GitHub-Delivery": delivery_id, "X-Hub-Signature-256": signature})

    async with TestClient(TestServer(app)) as client:
        db = raw_holder(adapter._message_handler.__self__.session_authority.persistence)
        assert (await _post(client, "eat this", "d-eat")).status == 202
        assert sent == ["plugin took it"] and not db._read_all("SELECT 1 FROM session_admissions")
        assert (await _post(client, "keep this", "d-keep")).status == 202
        assert (await _post(client, "keep this", "d-keep")).status in (200, 202)
        rows = db._read_all("SELECT request_id FROM session_admissions")
    assert [row["request_id"] for row in rows] == ["d-keep"]
    assert fired == ["d-eat", "d-keep"]


def _local_event(text="338 done", internal=False):
    source = SessionSource(platform=Platform.LOCAL, chat_id="sid-1", user_id="uid:501", chat_type="dm")
    return MessageEvent(text=text, message_id="adm-1", source=source, internal=internal)


class _Transcript:
    """The async session store facade: one routed session and the rows written to it."""

    def __init__(self, runner, session_id="sid-1"):
        self.rows, self.session_id, self._store = [], session_id, runner.session_store
        runner._async_session_store = self  # what ``GatewayRunner.async_session_store`` hands out

    async def lookup_by_session_key(self, _key):
        return SimpleNamespace(session_id=self.session_id) if self.session_id else None

    async def append_to_transcript(self, session_id, row):
        self.rows.append((session_id, row["role"], row["content"]))


def _executing(viewer=True, finite=False):
    """The contextvars ``execute_admission`` binds around a claimed row's run."""
    import contextlib

    import gateway.session_finite as finite_mod
    import gateway.session_ingress as ingress

    @contextlib.contextmanager
    def scope():
        tokens = [(ingress.executing_admission, ingress.executing_admission.set(True)),
                  (ingress.viewer_turn, ingress.viewer_turn.set(SimpleNamespace() if viewer else None)),
                  (finite_mod._finite_turn, finite_mod._finite_turn.set(finite))]
        try:
            yield
        finally:
            for var, token in reversed(tokens):
                var.reset(token)
    return scope()


@pytest.mark.asyncio
async def test_a_local_viewer_turn_is_offered_once_at_execution_and_saved_as_a_short_turn():
    """Desktop / Conduit Bot Chat input has no ingress offer: its row's execution is the one offer.
    A consumed turn never reaches the agent; its message and reply land in the transcript."""
    from gateway.run_inbound_hooks import GatewayInboundHooksMixin

    fired = []
    _register(lambda **kwargs: fired.append(kwargs) or (
        {"action": "handled", "reply": "#338 done.", "persist": True} if kwargs["text"] == "338 done" else None))
    runner = _runner()
    store = _Transcript(runner)
    event = _local_event()
    with _executing():
        assert await GatewayInboundHooksMixin._hm_post_admission_consume(
            runner, event, event.source, "agent:main:local:dm:sid-1") == (True, "#338 done.")
        assert await GatewayInboundHooksMixin._hm_post_admission_consume(
            runner, _local_event("hello"), event.source, "agent:main:local:dm:sid-1") == (False, None)
    assert [f["platform"] for f in fired] == ["local", "local"]
    assert fired[0]["source"]["user_id"] == "uid:501" and fired[0]["session_key"] == "agent:main:local:dm:sid-1"
    # Only the consumed turn is written: the other one is the agent's to persist.
    assert store.rows == [("sid-1", "user", "338 done"), ("sid-1", "assistant", "#338 done.")]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["producer_row", "finite_prompt", "internal", "command", "messaging"])
async def test_only_a_local_viewers_own_message_is_offered_at_execution(case):
    """A producer row (automation, cron, a Bot Chat delivery), a ``-z`` prompt, an internal event, a
    command and a messaging row (offered at ingress) are never offered while they execute."""
    from gateway.run_inbound_hooks import GatewayInboundHooksMixin

    fired = []
    _register(lambda **kwargs: fired.append(kwargs) or {"action": "handled", "reply": "taken"})
    runner = _runner()
    _Transcript(runner)
    event = {"internal": _local_event(internal=True), "command": _local_event("/status"),
             "messaging": _event()}.get(case, _local_event())
    with _executing(viewer=case != "producer_row", finite=case == "finite_prompt"):
        assert await GatewayInboundHooksMixin._hm_post_admission_consume(
            runner, event, event.source, "key") == (False, None)
    assert fired == []


@pytest.mark.asyncio
async def test_a_failed_transcript_write_still_delivers_the_reply():
    from gateway.run_inbound_hooks import GatewayInboundHooksMixin

    _register(lambda **_kwargs: {"action": "handled", "reply": "#338 done.", "persist": True})
    runner = _runner()
    runner._async_session_store = SimpleNamespace(
        _store=runner.session_store, lookup_by_session_key=AsyncMock(side_effect=OSError("db gone")))
    event = _local_event()
    with _executing():
        assert await GatewayInboundHooksMixin._hm_post_admission_consume(
            runner, event, event.source, "key") == (True, "#338 done.")


@pytest.mark.asyncio
async def test_the_executing_local_turn_reaches_the_hook_through_handle_message():
    """The in-slot call site: a consumed Bot Chat turn returns its reply and never runs the agent."""
    _register(lambda **kwargs: {"action": "handled", "reply": "#338 done.", "persist": True}
              if kwargs["text"] == "338 done" else None)
    runner = _runner()
    runner.adapters[Platform.LOCAL] = SimpleNamespace(send=AsyncMock())
    store = _Transcript(runner)
    with _executing():
        assert await runner._handle_message(_local_event()) == "#338 done."
        runner._handle_message_with_agent.assert_not_awaited()
        assert await runner._handle_message(_local_event("what is late?")) == "agent-ok"
    assert [role for _sid, role, _text in store.rows] == ["user", "assistant"]


@pytest.mark.asyncio
async def test_a_consumed_local_turn_is_kept_out_of_the_transcript_unless_the_plugin_asks():
    """Without ``"persist": True`` a consumed turn reaches neither the transcript nor the model's history
    (no agent run reads or writes it); the reply is still delivered. The admission record keeps the
    raw input, as for every local message: ``persist`` governs only the transcript."""
    _register(lambda **kwargs: {"action": "handled", "reply": "Stored it, not in the chat."})
    runner = _runner()
    runner.adapters[Platform.LOCAL] = SimpleNamespace(send=AsyncMock())
    store = _Transcript(runner)
    with _executing():
        assert await runner._handle_message(_local_event("my api key is sk-secret")) == "Stored it, not in the chat."
    runner._handle_message_with_agent.assert_not_awaited()
    assert store.rows == []
