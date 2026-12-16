"""Faults that belong to the host, not the card, never spend the card's retry budget.

Three incidents on one board (2026-12-10 and 2026-12-13): the checkout moved under a running gateway
and every spawned worker died at bootstrap (26 crashes, 15 cards, each charged a failure); a forced
gateway restart interrupted live workers (exit 130) and two restarts put the card back in Blocked;
and a card parked on its own PR logged one ``respawn_guarded`` event per tick for 13 hours.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def _run_and_lose(conn, tid: str, exit_code: int) -> None:
    """Claim *tid*, then book a managed worker that exited with *exit_code*."""
    host = kb._claimer_id().split(":", 1)[0]
    task = kb.claim_task(conn, tid, claimer=f"{host}:owner")
    assert task is not None
    submitter, interpreter = _dead_pid(), _dead_pid()
    kbd._set_worker_pid(conn, tid, submitter)
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_bound", {"pid": interpreter, "claim_lock": task.claim_lock,
                         "started_at": "x"}, run_id=task.current_run_id)
        kb._append_event(conn, tid, "worker_result", {"pid": interpreter, "claim_lock": task.claim_lock,
                         "exit_code": exit_code, "last_output": ""}, run_id=task.current_run_id)
    kbd.detect_crashed_workers(conn)


def _state(conn, tid: str):
    return conn.execute("SELECT status, consecutive_failures FROM tasks WHERE id=?", (tid,)).fetchone()


def test_owner_interrupt_exit_130_spends_no_retry_budget(conn):
    tid = kb.create_task(conn, title="interrupted", assignee="w")
    for _ in range(kbd.DEFAULT_FAILURE_LIMIT + 1):  # more restarts than the limit allows failures
        _run_and_lose(conn, tid, 130)
        assert tuple(_state(conn, tid)) == ("ready", 0)


def test_an_ordinary_nonzero_exit_still_counts(conn):
    tid = kb.create_task(conn, title="real crash", assignee="w")
    _run_and_lose(conn, tid, 1)
    assert tuple(_state(conn, tid)) == ("ready", 1)


def test_no_workers_spawn_while_the_checkout_is_ahead_of_the_gateway(
    conn, all_assignees_spawnable, monkeypatch,
):
    monkeypatch.setattr(kbd, "_code_skew", lambda: ("aaaaaaaaaa", "bbbbbbbbbb"))
    spawns = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    kb.create_task(conn, title="waits", assignee="alice")
    res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert not spawns and not res.spawned
    assert res.code_skew == ("aaaaaaaaaa", "bbbbbbbbbb")
    assert "code_skew=aaaaaaaaaa->bbbbbbbbbb" in kbd.describe_suppression([res])

    monkeypatch.setattr(kbd, "_code_skew", lambda: None)  # the gateway restarted onto the new tree
    res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
    assert len(spawns) == 1 and res.code_skew is None


def test_a_gateway_with_no_boot_revision_never_reads_skew():
    # The CLI dispatcher records no boot revision; the guard must stay off there.
    assert kbd._code_skew() is None


def test_a_held_card_logs_one_respawn_guarded_event_per_reason(conn, all_assignees_spawnable, monkeypatch):
    tid = kb.create_task(conn, title="parked on its PR", assignee="alice")
    reason = {"value": "active_pr"}
    monkeypatch.setattr(kbd, "check_respawn_guard", lambda *a, **k: reason["value"])

    def count() -> int:
        return conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id=? AND kind='respawn_guarded'",
                            (tid,)).fetchone()[0]

    for _ in range(5):
        res = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 42)
        assert dict(res.respawn_guarded) == {tid: "active_pr"}  # the tick result still reports it
    assert count() == 1
    reason["value"] = "recent_success"
    kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 42)
    kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 42)
    assert count() == 2
