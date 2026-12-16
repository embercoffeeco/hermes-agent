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
from hermes_cli import kanban_owner_recovery as kor


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "60")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def _run_and_lose(conn, tid: str, exit_code: int, *, owner_says: str | None = None) -> None:
    """Claim *tid*, then book a managed worker that exited with *exit_code*.

    ``owner_says`` is the outcome the owner's admission ledger holds for the run (None: no receipt).
    """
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
        if owner_says:
            kb._append_event(conn, tid, "owner_admitted", {"db": "x", "session_id": "s", "request_id": "r",
                             "pid": interpreter, "birth": "b"}, run_id=task.current_run_id)
    kbd.detect_crashed_workers(conn)


@pytest.fixture
def owner_ledger(monkeypatch):
    """The owner's admission row for every receipt: terminal, settled with the given outcome."""
    outcome = {"value": "interrupted"}
    monkeypatch.setattr(kor, "_admission_row", lambda receipt: ("terminal", outcome["value"]))
    return outcome


def _state(conn, tid: str):
    return conn.execute("SELECT status, consecutive_failures FROM tasks WHERE id=?", (tid,)).fetchone()


def test_an_interrupt_the_owner_recorded_spends_no_retry_budget(conn, owner_ledger):
    tid = kb.create_task(conn, title="interrupted", assignee="w")
    for _ in range(kbd._INTERRUPT_STREAK_CAP):
        _run_and_lose(conn, tid, 130, owner_says="interrupted")
        assert tuple(_state(conn, tid)) == ("ready", 0)
    run = conn.execute("SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC", (tid,)).fetchone()
    assert run["outcome"] == "crashed" and '"interrupted": true' in run["metadata"]
    assert kbd.check_respawn_guard(conn, tid) == "interrupted_cooldown"  # spaced, not an instant respawn


def test_a_card_interrupted_past_the_cap_is_charged_like_any_crash(conn, owner_ledger):
    tid = kb.create_task(conn, title="always interrupted", assignee="w")
    for _ in range(kbd._INTERRUPT_STREAK_CAP):
        _run_and_lose(conn, tid, 130, owner_says="interrupted")
    _run_and_lose(conn, tid, 130, owner_says="interrupted")
    assert tuple(_state(conn, tid)) == ("ready", 1)
    _run_and_lose(conn, tid, 130, owner_says="interrupted")
    assert _state(conn, tid)["status"] == "blocked"


def test_exit_130_with_no_owner_record_is_a_plain_crash(conn):
    # A worker that prints the 130 trailer but has no owner receipt (or one the owner did not settle
    # interrupted) never earns the exemption: two in a row block the card.
    tid = kb.create_task(conn, title="self-reported 130", assignee="w")
    _run_and_lose(conn, tid, 130)
    assert tuple(_state(conn, tid)) == ("ready", 1)
    assert kbd.check_respawn_guard(conn, tid) != "interrupted_cooldown"
    _run_and_lose(conn, tid, 130)
    assert _state(conn, tid)["status"] == "blocked"


def test_exit_130_the_owner_settled_as_something_else_is_a_plain_crash(conn, owner_ledger):
    owner_ledger["value"] = "completed"
    tid = kb.create_task(conn, title="owner disagrees", assignee="w")
    _run_and_lose(conn, tid, 130, owner_says="completed")
    assert tuple(_state(conn, tid)) == ("ready", 1)


def test_an_ordinary_nonzero_exit_still_counts(conn, owner_ledger):
    tid = kb.create_task(conn, title="real crash", assignee="w")
    _run_and_lose(conn, tid, 1, owner_says="interrupted")
    assert tuple(_state(conn, tid)) == ("ready", 1)


def test_no_workers_spawn_while_the_worker_protocol_is_ahead_of_the_gateway(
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


def test_only_a_change_to_the_worker_protocol_files_counts_as_skew(tmp_path, monkeypatch):
    """A commit to the live checkout that leaves the worker protocol alone must not stall the board."""
    from gateway import code_skew

    for name in code_skew.PROTOCOL_FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("v1")
    (tmp_path / "unrelated.py").write_text("v1")
    monkeypatch.setattr(code_skew, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_skew, "_boot_protocol", None)
    assert code_skew.detect_protocol_skew() is None  # no boot digest: never a false positive
    code_skew.record_boot_fingerprint()
    assert code_skew.detect_protocol_skew() is None

    (tmp_path / "unrelated.py").write_text("v2")
    assert code_skew.detect_protocol_skew() is None

    (tmp_path / code_skew.PROTOCOL_FILES[0]).write_text("v2")
    boot, disk = code_skew.detect_protocol_skew()
    assert boot != disk

    (tmp_path / code_skew.PROTOCOL_FILES[0]).unlink()  # mid-checkout: unreadable proves nothing
    assert code_skew.detect_protocol_skew() is None
