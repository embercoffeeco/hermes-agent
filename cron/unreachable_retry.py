"""Automatic bounded re-runs for scheduled fires that provably ran no tools.

Inspired by Claude Cowork (desktop changelog v1.46388.1, 2026-09-04): "automatic re-runs
(after 5, 15, and 30 minutes) for a scheduled task that could not reach the model at all,
for example right after the computer wakes behind a VPN."

The classes are deliberately narrow:

* model-unreachable: a transient network/DNS failure with zero completed API calls;
* session-storage-busy: the turn failed closed on a locked session store before any
  tool call or tool result in the current turn (#138160).

Either way, re-running cannot double a tool side effect — unlike a generic failure
retry (see PR #16512), which has to answer for one-shot dispatch accounting and mid-run
side effects. Recurring jobs only: finite one-shots are pre-claimed by
``claim_dispatch`` (at-most-times, #38758) and must not regain a consumed dispatch here.

While a retry is pending the failure notice is suppressed (Cowork re-runs silently); a
run that gets past the transient gate — success or not — resets the ladder. Disable with
``cron.retry_unreachable: false`` in config.yaml.
"""

from __future__ import annotations

import logging
from datetime import datetime
from itertools import pairwise
from typing import Any, Dict, Optional

from cron import extra_fire
from cron.constants import is_recurring
from hermes_time import now as _hermes_now

logger = logging.getLogger("cron.scheduler")

# Cowork's ladder: re-run after 5, 15, then 30 minutes; then give up until the
# schedule's own next occurrence.
RETRY_DELAYS_SECONDS: tuple[int, ...] = (300, 900, 1800)

MODEL_UNREACHABLE_CAUSE = "model_unreachable"
STORAGE_BUSY_CAUSE = "storage_busy"

# A locked session store has already outwaited the store's own write patience by
# the time the turn fails closed, so its ladder is shorter: two re-runs, then the
# schedule's own next occurrence.
STORAGE_BUSY_RETRY_DELAYS_SECONDS: tuple[int, ...] = (60, 300)

_RETRY_DELAYS_BY_CAUSE: dict[str, tuple[int, ...]] = {
    MODEL_UNREACHABLE_CAUSE: RETRY_DELAYS_SECONDS,
    STORAGE_BUSY_CAUSE: STORAGE_BUSY_RETRY_DELAYS_SECONDS,
}

# The openai SDK's APIConnectionError message (any OpenAI-compatible provider), as relayed by a failed agent result.
CONNECTION_ERROR_TEXT = "Connection error."

# Persisted on the job while a retry cycle is active: {"attempt": <1-based count of
# retries already scheduled>, "at": <ISO instant of the pending retry>, "expr": <the cron
# expression it was planned under>, "cause": <which transient class parked it>}. Cleared
# by any run that gets past the transient gate.
STATE_KEY = "unreachable_retry"

# Persisted on the job while a once-a-day net is armed: {"at": <ISO instant of the pending
# re-run>, "expr": <the cron expression it was planned under>}. Same fingerprint rule as the
# ladder: a hand-edited expression does not inherit the pending re-run. One retry only, never
# re-armed by its own failure.
DAILY_STATE_KEY = "daily_retry"

# The once-a-day net waits this long, not the ladder's five minutes: a daily job's next natural
# occurrence is a whole day away, so a short wait costs nothing and still clears a brief blip.
DAILY_RETRY_DELAY_SECONDS = 60

# A schedule "fires once a day" when no two of its occurrences land within this window: one fire
# per calendar day (daily, weekdays, monthly, yearly). Two occurrences inside a day mean the next
# one is close enough to carry the work, which is what the ladder already covers.
DAILY_MIN_GAP_SECONDS = 20 * 3600


def retry_enabled(cfg: Optional[dict] = None) -> bool:
    """``cron.retry_unreachable`` — default ON (spend-neutral: only fires when zero
    model calls were made)."""
    if cfg is None:
        try:
            from hermes_cli.config import load_config

            cfg = load_config() or {}
        except Exception:  # config unreadable — keep the reliability default
            return True
    cron_cfg = (cfg or {}).get("cron")
    if not isinstance(cron_cfg, dict):
        return True
    return cron_cfg.get("retry_unreachable") is not False


def is_model_unreachable_failure(exc: BaseException, agent: Any = None) -> bool:
    """True when *exc* is a transient network/DNS failure and *agent* (may be ``None``)
    never completed a model call — the run consumed nothing and executed nothing."""
    if int(getattr(agent, "session_api_calls", 0) or 0) > 0:
        return False
    from cron.scheduler_preflight import _is_transient_provider_resolve_error

    # The agent loop exhausts its own retries on an SDK APIConnectionError and reports only its
    # text; the scheduler re-raises that as a bare RuntimeError with no cause chain to walk.
    return _is_transient_provider_resolve_error(exc) or str(exc).strip() == CONNECTION_ERROR_TEXT


def is_session_storage_busy_failure(result: Any) -> bool:
    """True for a locked-store turn failure no tool of the turn ran before.

    The finalizer stamps ``session_persistence_failed:locked`` when a write hit
    the SQLite lock; on the tool round that is either the tool-call row (saved
    BEFORE its tools run, ``agent/turn_tool_round.py``) or a tool result saved
    after one ran. ``tool_calls_attempted`` (``agent/turn_tool_tally.py``, set
    at the single tool-dispatch seam and exported only when non-zero) is the
    turn-wide proof that nothing was dispatched, whatever a context engine did
    to the transcript."""
    return (isinstance(result, dict) and result.get("failed") is True
            and result.get("failure_reason") == "session_persistence_failed:locked"
            and not result.get("tool_calls_attempted"))


def flag_transient_retry_failure(
    job: dict[str, Any], exc: BaseException, agent: Any = None, result: Any = None,
) -> Optional[str]:
    """Flag a failed run for the bounded ladder; returns its cause or ``None``.

    A run the re-run cannot repeat is never flagged; its failure alerts and the job waits
    for its own next occurrence:

    * a pre-run ``script`` already ran and may have consumed its trigger (a deleted
      readiness file): the re-run sees ``wakeAgent: false`` and records an empty success;
    * a ``monitor_script``/``monitor_url`` source stored the changed output's hash before
      the agent ran (``cron/monitor.py``): the re-run sees no change and stays silent;
    * a manual run-now (``extra_fire``) or a run scoped by a one-fire ``manual_run_prompt``:
      completion consumes that prompt and keeps the pending slot, so a re-run would move
      the slot and run the base prompt instead."""
    if (job.get("script") or job.get("monitor_script") or job.get("monitor_url")
            or job.get("manual_run_prompt") or extra_fire.is_extra(job)):
        return None
    if is_model_unreachable_failure(exc, agent):
        job["_model_unreachable"] = True
        return MODEL_UNREACHABLE_CAUSE
    if is_session_storage_busy_failure(result):
        job["_session_storage_busy"] = True
        return STORAGE_BUSY_CAUSE
    return None


def _normalize_cause(cause: Any) -> str:
    return cause if cause in _RETRY_DELAYS_BY_CAUSE else MODEL_UNREACHABLE_CAUSE


def _retry_cause(job: dict[str, Any]) -> str:
    if job.get("_session_storage_busy"):
        return STORAGE_BUSY_CAUSE
    if job.get("_model_unreachable"):
        return MODEL_UNREACHABLE_CAUSE
    return _normalize_cause((job.get(STATE_KEY) or {}).get("cause"))


def _retry_delays(cause: Any) -> tuple[int, ...]:
    return _RETRY_DELAYS_BY_CAUSE[_normalize_cause(cause)]


def _ladder_applies(job: dict[str, Any]) -> bool:
    """The ladder's applicability gate: recurring, not paused, and enabled in config."""
    return is_recurring(job) and job.get("state") != "paused" and retry_enabled()


def _ladder_instant(job: dict[str, Any], natural_next: Optional[datetime],
                    now: datetime, cause: Any = None) -> Optional[datetime]:
    """The ladder instant ``plan_retry`` parks for this flagged failure, or None when it
    parks nothing: not recurring, paused, disabled, ladder exhausted, or the schedule's
    own *natural_next* fires at or before the rung. The single source of that decision
    for ``plan_retry`` and ``will_retry``."""
    delays = _retry_delays(_retry_cause(job) if cause is None else cause)
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if attempt >= len(delays) or not _ladder_applies(job):
        return None
    # late: jobs imports this module's helpers
    from cron.jobs import _instant_at_or_before, _seconds_after

    retry_dt = _seconds_after(now, delays[attempt])
    if natural_next is not None and _instant_at_or_before(natural_next, retry_dt):
        return None  # the natural occurrence IS the retry
    return retry_dt


def will_retry(job: dict[str, Any]) -> bool:
    """True iff ``plan_retry`` will park a re-run for this flagged failure, so the scheduler
    may hold the interim notice. Called before ``mark_job_run``."""
    repeat = job.get("repeat") or {}
    times = repeat.get("times")
    counted = 0 if is_retry_run(job) else 1  # a ladder re-run does not count (``ladder_rung``)
    if times is not None and times > 0 and int(repeat.get("completed") or 0) + counted >= times:
        return False  # _advance_after_run completes the job; plan_retry never runs
    from cron.jobs import _parse_aware, compute_next_run

    now = _hermes_now()
    natural_next = _parse_aware(compute_next_run(
        job.get("schedule") or {}, now.isoformat(), timezone=job.get("timezone")))
    if natural_next is None:
        # The natural occurrence is uncomputable (e.g. croniter missing): _advance_after_run
        # leaves the record state=error — terminal — so plan_retry never runs either.
        return False
    return _ladder_instant(job, natural_next, now) is not None


def clear_state(job: dict[str, Any]) -> None:
    """A run got past the transient gate (any outcome): the ladder resets."""
    job.pop(STATE_KEY, None)
    job.pop(DAILY_STATE_KEY, None)


def is_retry_fire(job: dict[str, Any], next_run: str) -> bool:
    """True for the exact instant parked by ``plan_retry`` or ``plan_daily_retry`` (both off the
    cron lattice, so the stale-schedule guard must let them fire once).

    The expression fingerprint keeps a direct ``jobs.json`` schedule edit from inheriting the
    exception, as in ``cron.quota_hold.is_recovery_fire``.
    """
    expr = (job.get("schedule") or {}).get("expr")
    for key in (STATE_KEY, DAILY_STATE_KEY):
        state = job.get(key) or {}
        if state.get("at") == next_run and state.get("expr") == expr:
            return True
    return False


def is_retry_run(job: dict[str, Any]) -> bool:
    """True when this dispatch snapshot fired a parked re-run (ladder or once-a-day net): a
    re-run of an occurrence that already counted toward ``repeat``, so it must not count again.
    Manual runs carry no ``_scheduled_instant`` and always count."""
    from cron.occurrences import scheduled_instant

    instant = job.get("_scheduled_instant")
    if instant is None:
        return False
    return any(
        scheduled_instant((job.get(key) or {}).get("at")) == instant
        for key in (STATE_KEY, DAILY_STATE_KEY)
    )


def plan_retry(job: dict[str, Any], *, cause: Any = MODEL_UNREACHABLE_CAUSE) -> bool:
    """Called under the jobs lock AFTER ``_advance_after_run`` computed the schedule's
    natural ``next_run_at`` for a failed, flagged run. Pulls ``next_run_at`` earlier to
    the ladder instant when that is sooner than the natural occurrence; exhausted or
    inapplicable cycles clear state and leave the schedule untouched. Returns True when
    a retry was scheduled."""
    from cron.jobs import _parse_aware  # late: jobs imports this module's helpers

    cause = _normalize_cause(cause)
    delays = _retry_delays(cause)
    retry_dt = _ladder_instant(job, _parse_aware(job.get("next_run_at")), _hermes_now(), cause)
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if retry_dt is None:
        if attempt >= len(delays) and _ladder_applies(job):
            # Ladder exhausted: fall back to the natural schedule and reset so the NEXT
            # occurrence gets a fresh ladder if the transient condition persists.
            logger.warning(
                "Job '%s': %s after %d automatic re-runs — waiting for the "
                "scheduled occurrence at %s",
                job.get("name", job.get("id", "?")),
                "session storage still busy" if cause == STORAGE_BUSY_CAUSE else "model unreachable",
                attempt, job.get("next_run_at"))
        clear_state(job)
        return False
    delay = delays[attempt]
    retry_at = retry_dt.isoformat()
    job[STATE_KEY] = {
        "attempt": attempt + 1, "at": retry_at,
        "expr": job["schedule"].get("expr"), "cause": cause,
    }
    job["next_run_at"] = retry_at
    if job.get("state") != "paused":
        job["state"] = "scheduled"
    if cause == STORAGE_BUSY_CAUSE:
        logger.info(
            "Job '%s': session storage busy before any tool ran — automatic re-run %d/%d "
            "in %ds (at %s)",
            job.get("name", job.get("id", "?")), attempt + 1, len(delays), delay, retry_at)
    else:
        logger.info(
            "Job '%s': model unreachable with zero API calls — automatic re-run %d/%d in %ds "
            "(at %s)",
            job.get("name", job.get("id", "?")), attempt + 1, len(delays), delay, retry_at)
    return True


def fires_at_most_once_a_day(schedule: Optional[dict[str, Any]], timezone: Any = None) -> bool:
    """True when no two occurrences of *schedule* land within ``DAILY_MIN_GAP_SECONDS``.

    Only ``kind == "cron"`` qualifies: an interval job that happens to be 24h apart already
    re-anchors on its own next tick, and a one-shot has no next occurrence to protect. Judged
    from the schedule itself (eight successive occurrences, computed through
    ``cron.jobs.compute_next_run`` so the job's pinned zone applies), never from the failed
    run, so the answer does not depend on when the failure happened."""
    if not isinstance(schedule, dict) or schedule.get("kind") != "cron":
        return False
    from cron.jobs import compute_next_run

    anchor: Optional[str] = None
    instants: list[datetime] = []
    for _ in range(8):
        anchor = compute_next_run(schedule, anchor, timezone=timezone)
        if anchor is None:
            break
        from cron.jobs import _parse_aware

        parsed = _parse_aware(anchor)
        if parsed is None:
            break
        instants.append(parsed)
    if len(instants) < 2:
        return False
    return all(
        (later - earlier).total_seconds() >= DAILY_MIN_GAP_SECONDS
        for earlier, later in pairwise(instants)
    )


def _daily_net_applies(job: dict[str, Any]) -> bool:
    """The once-a-day net's gate: sparse cron schedule, not paused, enabled, and the ladder is
    not already parked (the ladder's five-minute re-run wins when it applies)."""
    if job.get(STATE_KEY):
        return False
    # Cron-only by kind, checked directly: legacy jobs.json records carry ``schedule`` as a
    # plain expression string, which ``is_recurring``'s ``.get("kind")`` cannot read.
    schedule = job.get("schedule")
    if not isinstance(schedule, dict) or schedule.get("kind") != "cron":
        return False
    if job.get("state") == "paused" or not retry_enabled():
        return False
    return fires_at_most_once_a_day(schedule, job.get("timezone"))


def _daily_retry_instant(job: dict[str, Any], now: datetime, *, pre_mark: bool = False) -> Optional[datetime]:
    """The instant the once-a-day net parks, or None when it parks nothing: the job already has
    a pending re-run, or its own natural occurrence is no later than the retry would be.

    ``pre_mark`` is the scheduler's question before ``mark_job_run``: ``next_run_at`` still points
    at the occurrence that just failed, so the natural-next comparison is skipped there."""
    if job.get(DAILY_STATE_KEY):
        if not is_retry_run(job):
            # A pending record blocks a second re-run only while its own fire is in flight. A
            # stale one (its re-run already ran and failed) is consumed here so the next day's
            # occurrence can arm the net again.
            job.pop(DAILY_STATE_KEY, None)
        else:
            return None  # one retry only: a failed retry waits for tomorrow
    if not _daily_net_applies(job):
        return None
    from cron.jobs import _instant_at_or_before, _parse_aware, _seconds_after

    retry_dt = _seconds_after(now, DAILY_RETRY_DELAY_SECONDS)
    if pre_mark:
        return retry_dt
    natural_next = _parse_aware(job.get("next_run_at"))
    if natural_next is not None and _instant_at_or_before(natural_next, retry_dt):
        return None
    return retry_dt


def daily_retry_applies(job: dict[str, Any]) -> bool:
    """True iff a failed run of this job will get the once-a-day re-run, so the scheduler may
    hold the failure notice until it has been tried. Called BEFORE ``mark_job_run``."""
    repeat = job.get("repeat") or {}
    times = repeat.get("times")
    if times is not None and times > 0:
        counted = 0 if is_retry_run(job) else 1
        if int(repeat.get("completed") or 0) + counted >= times:
            return False  # the run completes the job; there is no occurrence left to save
    return _daily_retry_instant(job, _hermes_now(), pre_mark=True) is not None


def plan_daily_retry(job: dict[str, Any]) -> bool:
    """Called under the jobs lock AFTER ``_advance_after_run`` for a failed run of a job that
    fires once a day. Pulls ``next_run_at`` forward to one re-run 60 seconds out and records it
    on the job, so the execution row can carry it. Returns True when a re-run was armed."""
    from cron.jobs import _parse_aware  # late: jobs imports this module's helpers

    retry_dt = _daily_retry_instant(job, _hermes_now())
    if retry_dt is None:
        return False
    retry_at = retry_dt.isoformat()
    job[DAILY_STATE_KEY] = {"at": retry_at, "expr": (job.get("schedule") or {}).get("expr")}
    job["next_run_at"] = retry_at
    if job.get("state") != "paused":
        job["state"] = "scheduled"
    logger.info(
        "Job '%s': once-a-day schedule failed — automatic re-run in %ds (at %s)",
        job.get("name", job.get("id", "?")), DAILY_RETRY_DELAY_SECONDS, retry_at)
    return True


def pending_daily_retry_at(job: dict[str, Any]) -> Optional[str]:
    """The instant of the armed once-a-day re-run, for the execution row. None when none."""
    from cron.occurrences import scheduled_instant

    instant = scheduled_instant((job.get(DAILY_STATE_KEY) or {}).get("at"))
    return instant
