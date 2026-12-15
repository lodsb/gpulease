"""The lease table: one SQLite file every client on the host shares.

There is no daemon. A lease is a row with the pid of the process holding
it; a row whose process is gone is swept by the next client that looks.
Each waiting client runs ``step`` while it waits: it sweeps, reads the
card, asks ``policy.decide`` and writes the grants and the requests to
yield, in one write transaction, so two clients never grant the same
memory twice. A holder learns that it was asked to yield from its row.

The file is ``GPULEASE_DIR/leases.db``; ``GPULEASE_DIR`` defaults to
``$XDG_STATE_HOME/gpulease`` (``~/.local/state/gpulease``).
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gpulease import card, policy

BUSY_S = 30.0  # how long a client waits for the table another one holds


def _wal(con: sqlite3.Connection) -> None:
    """Turn the table to WAL. SQLite refuses the switch at once while
    another connection holds the file, without waiting out the busy
    timeout, so two clients opening a new table together would fail: wait
    here instead, as long as the timeout. On a table in WAL already it is
    a read and never refused."""
    deadline = time.monotonic() + BUSY_S
    while True:
        try:
            con.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.01)


SCHEMA = """
CREATE TABLE IF NOT EXISTS leases (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    pid INTEGER NOT NULL,
    pid_start TEXT NOT NULL,
    priority INTEGER NOT NULL,
    vram_mb INTEGER NOT NULL,
    expected_s REAL,
    preemptable INTEGER NOT NULL DEFAULT 0,
    asked_at REAL NOT NULL,
    granted_at REAL,
    yield_asked_at REAL
)
"""
_COLUMNS = (
    "id, name, pid, priority, vram_mb, asked_at, granted_at, preemptable,"
    " yield_asked_at, expected_s"
)


def default_dir() -> Path:
    own = os.environ.get("GPULEASE_DIR")
    if own:
        return Path(own)
    state = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state) / "gpulease"


def _lease(row: tuple[Any, ...]) -> policy.Lease:
    (id_, name, pid, prio, vram, asked, granted, pre, yielded, expected) = row
    return policy.Lease(
        id=int(id_),
        name=str(name),
        pid=int(pid),
        priority=int(prio),
        vram_mb=int(vram),
        asked_at=float(asked),
        granted_at=None if granted is None else float(granted),
        preemptable=bool(pre),
        yield_asked_at=None if yielded is None else float(yielded),
        expected_s=None if expected is None else float(expected),
    )


class Broker:
    def __init__(
        self,
        directory: Path | None = None,
        memory: Callable[[], tuple[int, int]] = card.memory,
        clock: Callable[[], float] = time.time,
        processes: Callable[[], list[tuple[int, int]]] | None = None,
    ) -> None:
        self.directory = directory or default_dir()
        self.memory = memory
        self.clock = clock
        # the card's processes: the driver's with the driver's memory, none
        # beside a stand-in memory unless it is given
        self.processes = processes or (
            card.processes if memory is card.memory else list
        )

    def _connect(self) -> sqlite3.Connection:
        self.directory.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(
            self.directory / "leases.db", timeout=BUSY_S, isolation_level=None
        )
        _wal(con)
        con.execute(SCHEMA)
        return con

    def ask(
        self,
        name: str,
        vram_mb: int,
        priority: str = "batch",
        *,
        expected_s: float | None = None,
        preemptable: bool = False,
        pid: int | None = None,
    ) -> int:
        """A waiting lease; ``step`` grants it. Refused when it could never
        fit on the card."""
        prio = policy.priority_of(priority)
        total, _ = self.memory()
        if vram_mb < 0 or vram_mb > total - policy.RESERVE_MB:
            raise ValueError(
                f"{name}: {vram_mb} MiB asked; the card has"
                f" {total - policy.RESERVE_MB} MiB to lend"
            )
        pid = os.getpid() if pid is None else pid
        con = self._connect()
        try:
            cur = con.execute(
                "INSERT INTO leases (name, pid, pid_start, priority, vram_mb,"
                " expected_s, preemptable, asked_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    name,
                    pid,
                    card.started(pid),
                    prio,
                    vram_mb,
                    expected_s,
                    int(preemptable),
                    self.clock(),
                ),
            )
            return int(cur.lastrowid or 0)
        finally:
            con.close()

    @staticmethod
    def _sweep(con: sqlite3.Connection) -> None:
        for id_, pid, start in con.execute(
            "SELECT id, pid, pid_start FROM leases"
        ).fetchall():
            if not card.alive(int(pid), str(start)):
                con.execute("DELETE FROM leases WHERE id = ?", (id_,))

    def sweep(self) -> None:
        """End the leases of processes that are gone, so a look at the table
        does not show a holder that exited since the last ``step``."""
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            self._sweep(con)
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def step(self) -> list[policy.Lease]:
        """Sweep the leases of processes that are gone, grant what fits and
        ask holders to yield where the policy says; the leases after it."""
        total, used = self.memory()
        on_card = self.processes()
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            self._sweep(con)
            leases = self._all(con)
            now = self.clock()
            # which holder uses what; unknown when the driver lists nothing
            use = (
                card.by_lease({lease.pid for lease in leases}, on_card)
                if on_card
                else None
            )
            d = policy.decide(leases, total, used, now, use)
            con.executemany(
                "UPDATE leases SET granted_at = ? WHERE id = ?",
                [(now, i) for i in d.grant],
            )
            con.executemany(
                "UPDATE leases SET yield_asked_at = ? WHERE id = ?",
                [(now, i) for i in d.ask_yield],
            )
            con.execute("COMMIT")
            return self._all(con)
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _all(self, con: sqlite3.Connection) -> list[policy.Lease]:
        rows = con.execute(f"SELECT {_COLUMNS} FROM leases ORDER BY id").fetchall()
        return [_lease(r) for r in rows]

    def leases(self) -> list[policy.Lease]:
        con = self._connect()
        try:
            return self._all(con)
        finally:
            con.close()

    def get(self, lease_id: int) -> policy.Lease | None:
        con = self._connect()
        try:
            row = con.execute(
                f"SELECT {_COLUMNS} FROM leases WHERE id = ?", (lease_id,)
            ).fetchone()
        finally:
            con.close()
        return None if row is None else _lease(row)

    def set_priority(self, pid: int, priority: str) -> int:
        """Change the priority of the leases of process ``pid``, waiting or
        held: a server asked at ``batch`` that answers a person for a while.
        A request to yield it had is taken back, so the next ``step``
        decides again at the new priority. The number of leases changed;
        LookupError when the process holds none."""
        prio = policy.priority_of(priority)
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT pid_start FROM leases WHERE pid = ?", (pid,)
            ).fetchall()
            if not any(card.alive(pid, str(start)) for (start,) in rows):
                raise LookupError(f"no lease of pid {pid}")
            cur = con.execute(
                "UPDATE leases SET priority = ?, yield_asked_at = NULL"
                " WHERE pid = ? AND priority != ?",
                (prio, pid, prio),
            )
            return int(cur.rowcount)
        finally:
            con.close()

    def release(self, lease_id: int) -> None:
        con = self._connect()
        try:
            con.execute("DELETE FROM leases WHERE id = ?", (lease_id,))
        finally:
            con.close()
