"""Once-a-day cron jobs get one automatic 60-second re-run after a failed fire.

Contract (cron/unreachable_retry.py): a job whose cron schedule never fires twice inside
``DAILY_MIN_GAP_SECONDS`` loses its whole day when the single fire fails. After a failed run the
scheduler pulls ``next_run_at`` forward by ``DAILY_RETRY_DELAY_SECONDS``, records the instant on
the job (``DAILY_STATE_KEY``) so the execution row can carry it, and never arms a second re-run.
"""

from datetime import datetime, timedelta, UTC

import pytest

from cron import unreachable_retry as ur
from cron.executions import create_execution, finish_execution, get_execution
from cron.jobs import create_job, get_due_jobs, get_job, mark_job_run


@pytest.fixture
def tmp_cron_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _pin(monkeypatch, when: datetime) -> None:
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: when)
    monkeypatch.setattr(ur, "_hermes_now", lambda: when)


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("30 20 * * *", True),      # the evening closure that was lost
        ("0 8 * * 1-5", True),      # weekdays: the Fri to Mon gap is wider, never narrower
        ("0 6 * * 1,4", True),
        ("*/15 7-20 * * *", False),  # the change radar: fixes itself on its next fire
        ("0 9 * * *", True),
    ],
)
def test_once_a_day_schedules_are_recognised(tmp_cron_home, expr, expected):
    job = create_job("probe", expr)
    assert ur.fires_at_most_once_a_day(job["schedule"], job.get("timezone")) is expected


def test_interval_and_oneshot_jobs_never_qualify(tmp_cron_home):
    """An interval job re-anchors on its own next tick and a one-shot has no next occurrence."""
    assert ur.fires_at_most_once_a_day(create_job("poll", "every 24h")["schedule"]) is False
    once = create_job("once", (datetime.now(UTC) + timedelta(hours=2)).isoformat())
    assert ur.fires_at_most_once_a_day(once["schedule"]) is False


def test_failed_daily_fire_arms_one_retry_and_the_row_records_it(tmp_cron_home, monkeypatch):
    now = datetime(2026, 12, 4, 20, 30, tzinfo=UTC)
    _pin(monkeypatch, now)
    job_id = create_job("Proactive evening closure", "30 20 * * *")["id"]

    assert ur.daily_retry_applies(get_job(job_id)) is True
    assert mark_job_run(job_id, False, "RuntimeError: Connection error", daily_retry=True)

    j = get_job(job_id)
    retry_at = datetime.fromisoformat(j["next_run_at"])
    assert retry_at == now + timedelta(seconds=ur.DAILY_RETRY_DELAY_SECONDS)
    assert ur.pending_daily_retry_at(j) == retry_at.isoformat()

    # The re-run is genuinely due one second later, not re-anchored as a stale expression.
    _pin(monkeypatch, retry_at + timedelta(seconds=1))
    assert job_id in {due["id"] for due in get_due_jobs()}

    # And the execution row for the failed occurrence says where the re-run sits.
    exec_id = create_execution(job_id, source="builtin", scheduled_instant=now.isoformat())["id"]
    finish_execution(exec_id, success=False, error="RuntimeError: Connection error",
                     retry_at=ur.pending_daily_retry_at(j))
    assert get_execution(exec_id)["retry_at"] == retry_at.isoformat()


def test_retry_fire_that_fails_does_not_arm_another(tmp_cron_home, monkeypatch):
    """One retry only: a failed re-run waits for tomorrow's occurrence."""
    now = datetime(2026, 12, 4, 20, 30, tzinfo=UTC)
    _pin(monkeypatch, now)
    job_id = create_job("Proactive evening closure", "30 20 * * *")["id"]
    assert mark_job_run(job_id, False, "boom", daily_retry=True)
    retry_at = datetime.fromisoformat(get_job(job_id)["next_run_at"])

    # The scheduler's pre-mark question on the claimed re-run snapshot: no second retry.
    claimed = dict(get_job(job_id), _scheduled_instant=retry_at.isoformat())
    assert ur.daily_retry_applies(claimed) is False

    _pin(monkeypatch, retry_at)
    assert mark_job_run(job_id, False, "boom", daily_retry=False)
    j = get_job(job_id)
    assert j.get(ur.DAILY_STATE_KEY) is None
    assert datetime.fromisoformat(j["next_run_at"]) - retry_at > timedelta(hours=23)


def test_retry_that_succeeds_returns_to_the_normal_schedule(tmp_cron_home, monkeypatch):
    now = datetime(2026, 12, 4, 20, 30, tzinfo=UTC)
    _pin(monkeypatch, now)
    job_id = create_job("Proactive evening closure", "30 20 * * *")["id"]
    assert mark_job_run(job_id, False, "boom", daily_retry=True)
    retry_at = datetime.fromisoformat(get_job(job_id)["next_run_at"])

    _pin(monkeypatch, retry_at)
    assert mark_job_run(job_id, True)
    j = get_job(job_id)
    assert j.get(ur.DAILY_STATE_KEY) is None
    assert j["last_status"] == "ok"
    nxt = datetime.fromisoformat(j["next_run_at"])
    assert nxt == datetime(2026, 12, 5, 20, 30, tzinfo=UTC)


def test_frequent_jobs_and_the_unreachable_ladder_are_left_alone(tmp_cron_home, monkeypatch):
    now = datetime(2026, 12, 4, 20, 30, tzinfo=UTC)
    _pin(monkeypatch, now)
    radar = create_job("Proactive change radar", "*/15 7-20 * * *")["id"]
    assert ur.daily_retry_applies(get_job(radar)) is False
    assert mark_job_run(radar, False, "boom", daily_retry=False)
    assert datetime.fromisoformat(get_job(radar)["next_run_at"]) == now + timedelta(minutes=15)

    # A never-reached-the-model failure already has the 5/15/30-minute ladder: it wins.
    daily = create_job("nightly report", "30 20 * * *")["id"]
    assert mark_job_run(daily, False, "ConnectError: dns", model_unreachable=True, daily_retry=True)
    j = get_job(daily)
    assert j.get(ur.DAILY_STATE_KEY) is None
    assert datetime.fromisoformat(j["next_run_at"]) == now + timedelta(
        seconds=ur.RETRY_DELAYS_SECONDS[0])


def test_paused_and_finite_last_run_jobs_are_not_retried(tmp_cron_home, monkeypatch):
    _pin(monkeypatch, datetime(2026, 12, 4, 20, 30, tzinfo=UTC))
    paused = create_job("paused daily", "30 20 * * *", paused=True)
    assert ur.daily_retry_applies(get_job(paused["id"])) is False

    last = create_job("last daily", "30 20 * * *", repeat=1)["id"]
    assert ur.daily_retry_applies(get_job(last)) is False, "the run completes the job"
