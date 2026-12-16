"""Detect when the gateway is running stale code after a hot ``git pull``.

The gateway's ``sys.modules`` is frozen at boot.  If the checkout is updated
underneath it, a first-time lazy import can resolve a freshly-pulled module
against a stale cached dependency -> ImportError.  We snapshot the revision at
startup so risky callers (e.g. ``/model`` switching) can refuse with a clear
"restart the gateway" message.  If the revision can't be read (non-git install,
IO error) the boot snapshot stays ``None`` and detection no-ops — never a false positive.

One move is not skew: a commit that changes ``gateway/listener/accept.py`` alone, once this gateway
has replaced its listener (``accept_listener_only_move``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess

from hermes_cli._early_recovery import is_object_id
from hermes_cli._startup_fast import project_root_str
from hermes_cli._subprocess_compat import NO_LAZY_FETCH_ENV, noninteractive_git_env

_PROJECT_ROOT = Path(project_root_str())
# The whole ``git diff-tree -r -z`` answer when one regular file, the acceptor script, was edited;
# ``%d`` is the length of this checkout's object ids.
_ACCEPTOR_EDIT = rb":100(?:644|755) 100(?:644|755) [0-9a-f]{%d} [0-9a-f]{%d} M\0gateway/listener/accept\.py\0"
_GIT_TIMEOUT_S = 5.0
_boot_fingerprint: str | None = None
_listener_only_fingerprint: str | None = None

# The files that define the managed-worker wire protocol between the gateway (the owner) and the worker
# it spawns. A worker imports whatever is on disk, so when these change under a running gateway every
# spawned worker dies at bootstrap (2026-12-10: ``invalid_managed_worker_bootstrap``). Any other commit
# to the checkout leaves workers working, so the dispatcher gates on this, not on the whole-tree revision.
PROTOCOL_FILES = (
    "gateway/session_managed_worker.py",
    "agent/managed_worker.py",
    "gateway/session_kanban.py",
    "gateway/session_worker_construct.py",
)
_boot_protocol: str | None = None


def _fingerprint() -> str | None:
    """Current checkout fingerprint via the CLI's worktree-aware git-rev reader
    (``hermes_cli.main`` is always already imported in a gateway process)."""
    try:
        from hermes_cli.main import _read_git_revision_fingerprint

        return _read_git_revision_fingerprint(_PROJECT_ROOT)
    except Exception:
        return None


def _protocol_digest() -> str | None:
    """Digest of the worker-protocol files on disk, or None when any is unreadable (proves nothing)."""
    digest = hashlib.sha256()
    try:
        for name in PROTOCOL_FILES:
            digest.update(name.encode() + b"\0" + (_PROJECT_ROOT / name).read_bytes() + b"\0")
    except OSError:
        return None
    return digest.hexdigest()


def record_boot_fingerprint() -> None:
    """Snapshot the checkout revision and the worker-protocol digest at gateway startup (idempotent)."""
    global _boot_fingerprint, _boot_protocol
    if _boot_fingerprint is None:
        _boot_fingerprint = _fingerprint()
    if _boot_protocol is None:
        _boot_protocol = _protocol_digest()


def _only_acceptor_changed(boot: str, disk: str) -> bool:
    """Whether git shows an edit of the acceptor script as the whole difference between two fingerprints."""
    boot_ref, _, boot_sha = boot.rpartition(":")
    disk_ref, _, disk_sha = disk.rpartition(":")
    if boot_ref != disk_ref or not is_object_id(boot_sha) or not is_object_id(disk_sha):
        return False
    try:
        diff = subprocess.run(
            ["git", "diff-tree", "-r", "-z", "--no-renames", boot_sha, disk_sha], cwd=_PROJECT_ROOT,
            env={**noninteractive_git_env(), **NO_LAZY_FETCH_ENV}, stdin=subprocess.DEVNULL,
            capture_output=True, timeout=_GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    width = len(disk_sha)
    return diff.returncode == 0 and re.fullmatch(_ACCEPTOR_EDIT % (width, width), diff.stdout) is not None


def moved_fingerprint() -> str | None:
    """The checkout's fingerprint once it differs from the one recorded at boot, else ``None``."""
    current = _fingerprint() if _boot_fingerprint is not None else None
    return None if current == _boot_fingerprint else current


def accept_listener_only_move(moved: str | None) -> None:
    """After this gateway replaced its listener on the checkout at *moved*: stop reporting that move when
    the acceptor script is all it changed. The acceptor child runs that file by path and this process never
    imports it, so every module still to be imported here is the one it booted with. Holds for *moved* only,
    never for a later commit; anything git cannot confirm stays skew."""
    global _listener_only_fingerprint
    if moved is not None and _boot_fingerprint is not None and _only_acceptor_changed(_boot_fingerprint, moved):
        _listener_only_fingerprint = moved


def _short(fingerprint: str) -> str:
    """Render a ``git:<ref>:<sha>`` fingerprint as a compact label."""
    sha = fingerprint.rsplit(":", 1)[-1]
    return sha[:10] if sha and sha != "unresolved" and len(sha) > 10 else (sha or fingerprint)


def current_code_sha() -> str | None:
    """Full SHA for the checkout currently on disk, or None when unresolved."""
    fingerprint = _fingerprint()
    if fingerprint is None:
        return None
    sha = fingerprint.rsplit(":", 1)[-1]
    return sha if sha and sha != "unresolved" else None


def detect_code_skew() -> tuple[str, str] | None:
    """``(boot_rev, disk_rev)`` short labels if the checkout drifted since boot, else ``None``."""
    moved = moved_fingerprint()
    if moved is None or _boot_fingerprint is None or moved == _listener_only_fingerprint:
        return None
    return _short(_boot_fingerprint), _short(moved)


def detect_protocol_skew() -> tuple[str, str] | None:
    """``(boot, disk)`` short digests if the worker-protocol files changed since boot, else ``None``.

    Narrower than :func:`detect_code_skew`: a commit that leaves these files alone is not skew."""
    current = _protocol_digest() if _boot_protocol is not None else None
    if current is None or current == _boot_protocol:
        return None
    return _boot_protocol[:10], current[:10]
