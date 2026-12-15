"""The card's memory as the driver reports it, and whether a process lives.

``nvidia-smi`` is the truth about memory, not what a job declared: a
PyTorch process keeps what its allocator freed, and a process that took no
lease (a server started by hand) uses memory too. ``GPULEASE_SMI`` names
another command printing ``total, used`` in MiB, for a machine without
``nvidia-smi`` or a test; ``GPULEASE_SMI_APPS`` one printing a line ``pid,
used`` per process on the card.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

SMI_TIMEOUT_S = 10.0


class CardUnknown(RuntimeError):
    """The card's memory could not be read."""


def index() -> int:
    """The card leases are for (``GPULEASE_CARD``, default 0)."""
    return int(os.environ.get("GPULEASE_CARD", "0"))


def memory() -> tuple[int, int]:
    """The card's total and used memory, in MiB."""
    own = os.environ.get("GPULEASE_SMI")
    argv = (
        shlex.split(own)
        if own
        else [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used",
            "--format=csv,noheader,nounits",
            "-i",
            str(index()),
        ]
    )
    try:
        out = subprocess.run(
            argv, capture_output=True, text=True, timeout=SMI_TIMEOUT_S, check=True
        ).stdout
        total, used = (int(float(x)) for x in out.strip().splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        raise CardUnknown(f"{argv[0]}: {exc}") from exc
    return total, used


def processes() -> list[tuple[int, int]]:
    """The processes on the card and the MiB each uses; empty when the
    driver does not say (no ``nvidia-smi``, or a fake one for memory only)."""
    own = os.environ.get("GPULEASE_SMI_APPS")
    if own is None and os.environ.get("GPULEASE_SMI"):
        return []  # a stand-in card has no processes unless it says so
    argv = (
        shlex.split(own)
        if own
        else [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
            "-i",
            str(index()),
        ]
    )
    try:
        out = subprocess.run(
            argv, capture_output=True, text=True, timeout=SMI_TIMEOUT_S, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.strip().splitlines():
        try:
            pid, used = (int(float(x)) for x in line.split(","))
        except ValueError:
            continue
        found.append((pid, used))
    return found


def parent(pid: int) -> int | None:
    """The process's parent, from ``/proc``; None where there is none."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            stat = f.read()
    except OSError:
        return None
    return int(stat.rsplit(")", 1)[-1].split()[1])


def _owner(pid: int, lease_pids: set[int]) -> int | None:
    """The lease's pid that ``pid`` is or runs below, None for none."""
    seen, at = 0, pid
    while at and at not in lease_pids and seen < 64:
        at = parent(at) or 0
        seen += 1
    return at if at in lease_pids else None


def unleased(
    lease_pids: set[int], on_card: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """The card's processes that no lease covers: neither a lease's process
    nor below one. Their memory is what a waiting lease may wait on for
    ever (a server left running by hand, the orphan of a job)."""
    return [(pid, used) for pid, used in on_card if _owner(pid, lease_pids) is None]


def by_lease(lease_pids: set[int], on_card: list[tuple[int, int]]) -> dict[int, int]:
    """The MiB the card's processes use, summed per lease pid they are or
    run below: what each holder has allocated of what it declared."""
    out: dict[int, int] = {}
    for pid, used in on_card:
        owner = _owner(pid, lease_pids)
        if owner is not None:
            out[owner] = out.get(owner, 0) + used
    return out


def started(pid: int) -> str:
    """When a process started, as the kernel counts it (``/proc``), so a
    pid used again by a later process is not taken for the lease's; empty
    where there is no ``/proc``."""
    if not sys.platform.startswith("linux"):
        return ""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            stat = f.read()
    except OSError:
        return ""
    # the name in parentheses may hold spaces: count from its end
    return stat.rsplit(")", 1)[-1].split()[19]


def alive(pid: int, start: str) -> bool:
    if start:
        return started(pid) == start
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
