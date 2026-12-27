"""Managed-worker stderr (its tracebacks and redirected prints) lands in the owning profile's
private, redacted, size-capped ``logs/managed-worker.log`` instead of being discarded."""
import asyncio
import io
import logging
import stat
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from gateway import session_managed_worker as managed
from gateway.session_contract import SessionRef

SECRET = 'sk-proj-' + 'Q' * 40
CRASH = f"""import sys
sys.stderr.write('Traceback (most recent call last):\\n')
sys.stderr.write('RuntimeError: provider refused api_key={SECRET} Authorization: Bearer {SECRET}\\n')
sys.stderr.flush()
raise SystemExit(1)
"""


@pytest.mark.platforms("linux")
def test_worker_stderr_reaches_a_private_redacted_profile_log(tmp_path, monkeypatch, caplog):
    from gateway import session_managed_worker as managed
    original = subprocess.Popen

    def crashing_child(args, **kwargs):
        return original([sys.executable, '-c', CRASH], **kwargs)
    monkeypatch.setattr(managed.subprocess, 'Popen', crashing_child)
    monkeypatch.setattr(managed, '_worker_env', lambda authority: None)
    authority = SimpleNamespace(profile_id=str(tmp_path), pending_results={}, waiters={},
                                adopt_agent=lambda session_id, generation, worker: None)
    row = {'admission_id': 'adm', 'principal_id': 'owner', 'generation': 3, 'payload': {'text': 'go'}}
    with caplog.at_level(logging.WARNING, logger='gateway.session_managed_worker'):
        with pytest.raises(EOFError):
            asyncio.run(asyncio.wait_for(managed.execute_managed(authority, SessionRef('p', 's'), row, None), 20))
    log = tmp_path / 'logs' / 'managed-worker.log'
    text = log.read_text()
    assert 'Traceback (most recent call last)' in text and 'RuntimeError: provider refused' in text
    assert SECRET not in text and 'QQQQQQQQQQ' not in text
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    # The loss warning names the exception class and points at the private log; the line stays there.
    lost = [r.getMessage() for r in caplog.records if 'Managed worker lost' in r.getMessage()]
    assert lost and 'RuntimeError' in lost[0] and 'managed-worker.log' in lost[0]
    assert 'provider refused' not in lost[0]
    assert SECRET not in lost[0] and 'QQQQQQQQQQ' not in lost[0]


def test_worker_log_tail_keeps_the_last_redacted_line(tmp_path):
    from gateway.session_managed_worker_log import StderrTail, drain_worker_stderr
    tail = StderrTail()
    assignment = 'opaque-assignment-secret-value'
    drain_worker_stderr(io.BytesIO(f'first {assignment}\n\n  ImportError: no name  \n\n'.encode()),
                        tmp_path / 'logs' / 'managed-worker.log', 7, lambda: [assignment], tail)
    assert tail.last() == 'ImportError: no name'


def test_worker_log_tail_is_capped_and_absent_without_stderr(tmp_path):
    from gateway.session_managed_worker_log import TAIL_CHARS, StderrTail, drain_worker_stderr
    tail = StderrTail()
    drain_worker_stderr(io.BytesIO(('x' * 5000 + '\n').encode()), tmp_path / 'logs' / 'managed-worker.log',
                        7, lambda: [], tail)
    assert tail.last() == 'x' * TAIL_CHARS
    empty = StderrTail()
    drain_worker_stderr(io.BytesIO(b''), tmp_path / 'logs' / 'managed-worker.log', 7, lambda: [], empty)
    assert empty.last() is None


def test_lost_cause_reads_the_tail_and_waits_for_a_finished_child(tmp_path):
    from gateway.session_managed_worker_log import StderrTail
    assert managed._lost_cause(SimpleNamespace(stderr_tail=None)) is None
    tail = StderrTail()
    tail.record('ImportError: cannot import name _GEMINI_NATIVE_PROVIDER_NAMES')
    live = SimpleNamespace(stderr_tail=tail, stderr_drain=None, process=SimpleNamespace(poll=lambda: None))
    assert managed._lost_cause(live) == 'ImportError'
    # An empty tail on a child that has already exited waits for the drain to reach EOF.
    pending = StderrTail()

    def late_drain():
        pending.record('RuntimeError: bootstrap refused')
    drain = threading.Thread(target=late_drain)
    drain.start()
    gone = SimpleNamespace(stderr_tail=pending, stderr_drain=drain, process=SimpleNamespace(poll=lambda: 1))
    assert managed._lost_cause(gone) == 'RuntimeError'
    drain.join()


def test_lost_cause_never_passes_anything_but_an_exception_class_name():
    from gateway.session_managed_worker_log import StderrTail
    for line, expected in [('requests.exceptions.ConnectionError: host=x', 'requests.exceptions.ConnectionError'),
                           ('user said: my password is hunter2', None), ('ExceptionGroupX: nope', None),
                           ('KeyError', 'KeyError')]:
        tail = StderrTail()
        tail.record(line)
        worker = SimpleNamespace(stderr_tail=tail, stderr_drain=None, process=SimpleNamespace(poll=lambda: None))
        assert managed._lost_cause(worker) == expected, line


def test_loss_warning_keeps_a_secret_tail_out_of_the_general_log(caplog):
    from gateway.session_managed_worker_log import StderrTail
    fake = 'ghp_' + 'Z' * 36  # not shaped like a pattern the redactor knows: only the class name may pass
    tail = StderrTail()
    tail.record(f'ValueError: token {fake} for chat "please keep this private"')
    worker = SimpleNamespace(stderr_tail=tail, stderr_drain=None,
                             process=SimpleNamespace(poll=lambda: None, pid=4242))
    authority = SimpleNamespace(profile_id='/home/x/.hermes/profiles/p')
    with caplog.at_level(logging.DEBUG):
        managed._warn_lost(authority, worker, 'managed_worker_failed', stopped=False)
        managed._warn_lost(authority, worker, 'managed_worker_stopped', stopped=True)
    text = '\n'.join(r.getMessage() for r in caplog.records)
    assert fake not in text and 'ZZZZZZZZ' not in text and 'keep this private' not in text
    failed, stopped = [r.getMessage() for r in caplog.records if 'Managed worker lost' in r.getMessage()]
    assert 'ValueError' in failed and 'pid 4242' in failed and 'managed-worker.log' in failed
    # A stop or cancellation reads no stderr at all.
    assert 'ValueError' not in stopped and 'pid 4242' in stopped


def test_worker_log_is_bounded_and_scrubs_the_workers_exact_secrets(tmp_path):
    from gateway.session_managed_worker_log import LOG_NAME, MAX_LOG_BYTES, drain_worker_stderr
    path = tmp_path / 'logs' / LOG_NAME
    assignment = 'opaque-assignment-secret-value'
    noise = (f'line {assignment} ' + 'x' * 200 + '\n') * 12_000 + 'y' * 300_000 + '\nlast\n'
    drain_worker_stderr(io.BytesIO(noise.encode()), path, 7, lambda: [assignment])
    files = [path.with_name(LOG_NAME + '.1'), path]  # oldest first
    assert all(f.stat().st_size <= MAX_LOG_BYTES for f in files)
    assert not list(path.parent.glob(LOG_NAME + '.2'))
    text = ''.join(f.read_text() for f in files)
    assert assignment not in text and '[truncated]' in text and text.endswith('[pid 7] last\n')
