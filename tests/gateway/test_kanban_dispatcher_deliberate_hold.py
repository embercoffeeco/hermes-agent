"""The dispatcher's "stuck" counter must ignore deliberate respawn holds.

A card whose recent comment holds a PR URL (``active_pr``) or that finished
inside the guard window (``recent_success``) is held back on purpose. Counting
those ticks as stuck produced a warning every five minutes forever, burying a
real dispatcher fault. Any other hold, or no hold at all, must still count.

The tick results here are plain stubs: the helpers only read the attributes a
dispatch pass sets, so the test needs no board and no database.
"""

from __future__ import annotations

from types import SimpleNamespace

from gateway.kanban_watchers import (
    _HEALTH_WINDOW,
    _holds_are_deliberate,
    _next_bad_ticks,
)


def _result(*, spawned=(), guarded=(), skipped_unassigned=(), rate_limited=(),
            skipped_locked=False, memory_pressure=None):
    return SimpleNamespace(
        spawned=list(spawned),
        skipped_unassigned=list(skipped_unassigned),
        respawn_guarded=list(guarded),
        rate_limited=list(rate_limited),
        skipped_locked=skipped_locked,
        memory_pressure=memory_pressure,
    )


def _tick(*, board="default", **kwargs):
    return [(board, _result(**kwargs))]


def test_active_pr_hold_is_deliberate():
    assert _holds_are_deliberate(_tick(guarded=[("t1", "active_pr")])) is True


def test_recent_success_hold_is_deliberate():
    assert _holds_are_deliberate(_tick(guarded=[("t1", "recent_success")])) is True


def test_mixed_deliberate_holds_across_boards_are_deliberate():
    results = _tick(guarded=[("t1", "active_pr")]) + _tick(
        board="ember", guarded=[("t2", "recent_success")])
    assert _holds_are_deliberate(results) is True


def test_blocker_auth_hold_is_not_deliberate():
    assert _holds_are_deliberate(_tick(guarded=[("t1", "blocker_auth")])) is False


def test_one_non_deliberate_hold_among_deliberate_ones_is_not_deliberate():
    guarded = [("t1", "active_pr"), ("t2", "blocker_auth")]
    assert _holds_are_deliberate(_tick(guarded=guarded)) is False


def test_no_hold_at_all_is_not_deliberate():
    assert _holds_are_deliberate(_tick()) is False
    assert _holds_are_deliberate([]) is False
    assert _holds_are_deliberate(None) is False


def test_tick_level_holds_are_not_deliberate():
    assert _holds_are_deliberate(
        _tick(guarded=[("t1", "active_pr")], rate_limited=["t9"])) is False
    assert _holds_are_deliberate(
        _tick(guarded=[("t1", "active_pr")], skipped_locked=True)) is False
    assert _holds_are_deliberate(
        _tick(guarded=[("t1", "active_pr")], memory_pressure="critical")) is False
    assert _holds_are_deliberate(
        _tick(guarded=[("t1", "active_pr")], skipped_unassigned=["t9"])) is False


def test_counter_holds_flat_on_deliberate_hold():
    bad = _HEALTH_WINDOW + 50
    for _ in range(100):
        bad = _next_bad_ticks(bad, ready_pending=True, any_spawned=False,
                              results=_tick(guarded=[("t1", "active_pr")]))
    assert bad == 0


def test_counter_climbs_on_a_real_fault():
    bad = 0
    for _ in range(_HEALTH_WINDOW):
        bad = _next_bad_ticks(bad, ready_pending=True, any_spawned=False,
                              results=_tick(guarded=[("t1", "blocker_auth")]))
    assert bad == _HEALTH_WINDOW


def test_counter_climbs_when_nothing_holds_the_ready_work():
    bad = 0
    for _ in range(3):
        bad = _next_bad_ticks(bad, ready_pending=True, any_spawned=False,
                              results=_tick())
    assert bad == 3


def test_counter_resets_on_spawn_and_on_idle_board():
    assert _next_bad_ticks(9, ready_pending=True, any_spawned=True,
                           results=_tick(guarded=[("t1", "blocker_auth")])) == 0
    assert _next_bad_ticks(9, ready_pending=False, any_spawned=False,
                           results=_tick(guarded=[("t1", "blocker_auth")])) == 0
