"""CDPSupervisor reconnect budget: a supervisor that attached once must not retry a dead
endpoint forever (#114172), and must stop without a warning when the endpoint is provably
gone (a cron job's Chromium exits with the job). No real Chrome — ``websockets.connect``
and the TCP probe are stubbed."""

from __future__ import annotations

import asyncio

import pytest
import websockets

from tools import browser_supervisor as bs


class _ClosingWebSocket:
    async def close(self):
        pass


@pytest.fixture
def unregister():
    task_ids: list[str] = []
    yield task_ids
    for task_id in task_ids:
        bs.SUPERVISOR_REGISTRY._pop(task_id)


def test_post_attach_reconnects_stop_at_budget_and_unregister(monkeypatch, unregister, caplog):
    """After the first attach, a dead endpoint gets MAX_POST_ATTACH_RECONNECT_FAILURES dials,
    one final warning, and the supervisor leaves the registry — never an unbounded loop."""
    supervisor = bs.CDPSupervisor(task_id="bounded-reconnect", cdp_url="ws://127.0.0.1:9222")
    bs.SUPERVISOR_REGISTRY._by_task[supervisor.task_id] = supervisor
    unregister.append(supervisor.task_id)
    budget = bs.MAX_POST_ATTACH_RECONNECT_FAILURES
    dials = 0

    async def connect(*_args, **_kwargs):
        nonlocal dials
        dials += 1
        if dials == 1:
            return _ClosingWebSocket()
        if dials <= budget + 1:
            raise ConnectionError("CDP endpoint is gone")
        await asyncio.Event().wait()  # would hang forever: the loop must never get here

    async def _noop(*_a, **_k):
        pass

    real_sleep = asyncio.sleep

    async def fast_sleep(_delay):
        await real_sleep(0)  # yield so wait_for's deadline can fire on an unbounded loop

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(supervisor, "_attach_initial_page", _noop)
    monkeypatch.setattr(supervisor, "_read_loop", _noop)
    # The endpoint still answers TCP (a Browserbase-style transient drop), so the budget applies.
    monkeypatch.setattr(bs, "_cdp_endpoint_reachable", lambda _url, **_kw: True)
    monkeypatch.setattr(bs.asyncio, "sleep", fast_sleep)

    with caplog.at_level("WARNING", logger="tools.browser_supervisor"):
        asyncio.run(asyncio.wait_for(supervisor._run(), timeout=2.0))

    assert dials == budget + 1  # attach + budgeted reconnects
    final = [r.getMessage() for r in caplog.records if "stopped after" in r.getMessage()]
    assert len(final) == 1 and f"{budget} failed reconnect" in final[0]
    assert supervisor.snapshot().active is False
    assert bs.SUPERVISOR_REGISTRY.get(supervisor.task_id) is None


def test_initial_connect_failure_stays_fatal_for_start(monkeypatch):
    """The budget is post-attach only: a first-dial failure still propagates to ``start()``."""
    supervisor = bs.CDPSupervisor(task_id="initial-failure", cdp_url="ws://127.0.0.1:9222")

    async def connect(*_args, **_kwargs):
        raise ConnectionError("CDP endpoint is unavailable")

    monkeypatch.setattr(websockets, "connect", connect)

    asyncio.run(supervisor._run())

    assert isinstance(supervisor._start_error, ConnectionError)
    assert supervisor._ready_event.is_set()
    assert supervisor.snapshot().active is False


def test_closed_port_stops_after_the_drop_without_warnings(monkeypatch, unregister, caplog):
    """A cron job's Chromium exits with the job: the port refuses connections, so the supervisor
    stops after the drop instead of dialing a dead port five times and burying real errors."""
    supervisor = bs.CDPSupervisor(task_id="cron:job:run", cdp_url="ws://127.0.0.1:9222")
    bs.SUPERVISOR_REGISTRY._by_task[supervisor.task_id] = supervisor
    unregister.append(supervisor.task_id)
    dials = 0

    async def connect(*_args, **_kwargs):
        nonlocal dials
        dials += 1
        return _ClosingWebSocket()  # attaches, then the read loop returns: the browser is gone

    async def _noop(*_a, **_k):
        pass

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(supervisor, "_attach_initial_page", _noop)
    monkeypatch.setattr(supervisor, "_read_loop", _noop)
    monkeypatch.setattr(bs, "_cdp_endpoint_reachable", lambda _url, **_kw: False)

    with caplog.at_level("WARNING", logger="tools.browser_supervisor"):
        asyncio.run(asyncio.wait_for(supervisor._run(), timeout=2.0))

    assert dials == 1  # never re-dials a closed port
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == []
    assert bs.SUPERVISOR_REGISTRY.get(supervisor.task_id) is None


def test_unprobeable_endpoint_keeps_the_retry_budget(monkeypatch, unregister, caplog):
    """A URL the probe cannot answer (unix socket, no host) must not be read as gone: the old
    retry-then-budget behaviour stays in place for it."""
    supervisor = bs.CDPSupervisor(task_id="unprobeable", cdp_url="ws://127.0.0.1:9222")
    bs.SUPERVISOR_REGISTRY._by_task[supervisor.task_id] = supervisor
    unregister.append(supervisor.task_id)
    budget = bs.MAX_POST_ATTACH_RECONNECT_FAILURES
    dials = 0

    async def connect(*_args, **_kwargs):
        nonlocal dials
        dials += 1
        if dials == 1:
            return _ClosingWebSocket()
        raise ConnectionError("CDP endpoint is gone")

    async def _noop(*_a, **_k):
        pass

    real_sleep = asyncio.sleep

    async def fast_sleep(_delay):
        await real_sleep(0)

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(supervisor, "_attach_initial_page", _noop)
    monkeypatch.setattr(supervisor, "_read_loop", _noop)
    monkeypatch.setattr(bs, "_cdp_endpoint_reachable", lambda _url, **_kw: None)
    monkeypatch.setattr(bs.asyncio, "sleep", fast_sleep)

    with caplog.at_level("WARNING", logger="tools.browser_supervisor"):
        asyncio.run(asyncio.wait_for(supervisor._run(), timeout=2.0))

    assert dials == budget + 1
    assert [r.getMessage() for r in caplog.records if "stopped after" in r.getMessage()]
    assert bs.SUPERVISOR_REGISTRY.get(supervisor.task_id) is None


def test_probe_reports_closed_and_open_ports():
    """The probe answers False for a refused port, True for a listening one, and None for
    anything it must not touch: unparsable URLs and remote (Browserbase) endpoints."""
    import socket

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        assert bs._cdp_endpoint_reachable(f"ws://127.0.0.1:{port}/devtools/browser/x") is True

    assert bs._cdp_endpoint_reachable(f"ws://127.0.0.1:{port}/devtools/browser/x") is False
    assert bs._cdp_endpoint_reachable("not-a-url") is None
    assert bs._cdp_endpoint_reachable("wss://connect.browserbase.com/devtools/browser/x") is None
