"""Who gets the card next: a pure function of the leases, the card's
memory and the time. No I/O, so every rule here is tested without a GPU.

The rules:

- A lease asks with a priority (``PRIORITIES``). While it waits it ages: one
  level more for each ``AGE_S`` seconds, up to ``interactive``, so a batch
  job is not starved by a stream of interactive asks, and nothing but a
  person reaches ``person``.
- The waiters are served strictly in order (effective priority, then the
  time they asked). The first that does not fit stops the line: a small
  job behind a large one waits too, or the large one would never find the
  card empty.
- What is free is the card's total less what ``nvidia-smi`` says is used,
  less what each held lease declared and its processes do not use yet,
  less ``RESERVE_MB``. A lease's declaration holds for as long as the
  lease: a server that loads its models when it is first asked (InvokeAI,
  2026-12-15) uses a few hundred MiB for hours, and counted only for its
  first minute, its card was handed to another. Where the driver does not
  say which process uses what, a held lease is counted as the larger of
  the card's use and what the holders declared together.
- When the first waiter does not fit, holders that said they may be
  preempted and whose priority is below the waiter's are asked to yield,
  the lowest priority and the latest granted first, until what they free
  covers the shortfall; when all of them together would not, none is
  asked. A holder frees what it declared, or what its processes use where
  that is more and the driver says so. A holder that did not say it may
  be preempted keeps the card until it ends.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PRIORITIES = {"background": 0, "batch": 1, "interactive": 2, "person": 3}
AGE_S = 600.0  # a wait of this long raises a waiter one level
RESERVE_MB = 512  # never handed out: the driver's and the desktop's margin


@dataclass(frozen=True)
class Lease:
    id: int
    name: str
    pid: int
    priority: int
    vram_mb: int
    asked_at: float
    granted_at: float | None = None
    preemptable: bool = False
    yield_asked_at: float | None = None
    expected_s: float | None = None

    @property
    def held(self) -> bool:
        return self.granted_at is not None


@dataclass
class Decision:
    grant: list[int] = field(default_factory=list)
    ask_yield: list[int] = field(default_factory=list)


def priority_of(name: str) -> int:
    try:
        return PRIORITIES[name]
    except KeyError:
        raise ValueError(f"priority {name!r}: one of {', '.join(PRIORITIES)}") from None


def effective(lease: Lease, now: float) -> int:
    """A waiter's priority after aging; a holder's as it asked."""
    if lease.held:
        return lease.priority
    aged = lease.priority + int(max(0.0, now - lease.asked_at) // AGE_S)
    return min(aged, max(lease.priority, PRIORITIES["interactive"]))


def free_mb(
    total_mb: int,
    used_mb: int,
    leases: list[Lease],
    use: dict[int, int] | None = None,
) -> int:
    """What the card can lend. ``use`` is the MiB the processes of each
    lease's pid use on the card (``card.by_lease``), None when the driver
    does not say."""
    declared: dict[int, int] = {}
    for lease in leases:
        if lease.held:
            declared[lease.pid] = declared.get(lease.pid, 0) + lease.vram_mb
    if use is None:
        return total_mb - max(used_mb, sum(declared.values())) - RESERVE_MB
    unallocated = sum(max(0, mb - use.get(pid, 0)) for pid, mb in declared.items())
    return total_mb - used_mb - unallocated - RESERVE_MB


def decide(
    leases: list[Lease],
    total_mb: int,
    used_mb: int,
    now: float,
    use: dict[int, int] | None = None,
) -> Decision:
    out = Decision()
    free = free_mb(total_mb, used_mb, leases, use)
    waiting = sorted(
        (lease for lease in leases if not lease.held),
        key=lambda lease: (-effective(lease, now), lease.asked_at, lease.id),
    )
    for w in waiting:
        if w.vram_mb <= free:
            out.grant.append(w.id)
            free -= w.vram_mb
            continue
        out.ask_yield = _to_yield(leases, w, w.vram_mb - free, now, use or {})
        break
    return out


def _to_yield(
    leases: list[Lease],
    waiter: Lease,
    short_mb: int,
    now: float,
    use: dict[int, int],
) -> list[int]:
    rank = effective(waiter, now)
    candidates = sorted(
        (h for h in leases if h.held and h.preemptable and h.priority < rank),
        key=lambda h: (h.priority, -(h.granted_at or 0.0)),
    )
    pids = [h.pid for h in leases if h.held]
    chosen: list[Lease] = []
    for h in candidates:
        if short_mb <= 0:
            break
        # what it frees: what it declared, which free_mb counts whether its
        # process allocated it yet or not, or what it uses beyond that. Use
        # is known per pid: with two leases of one pid, whose it is is not
        used = use.get(h.pid, 0) if pids.count(h.pid) == 1 else 0
        short_mb -= max(h.vram_mb, used)
        chosen.append(h)
    if short_mb > 0:
        return []  # yielding all of them would not make room: nobody is stopped
    return [h.id for h in chosen if h.yield_asked_at is None]
