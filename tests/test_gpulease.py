"""The policy is pure and tested as such; the lease table and ``gpu run``
against a card whose memory a test sets."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from gpulease import card, cli, client, policy
from gpulease.broker import Broker

ROOT = Path(__file__).parents[1]
L = policy.Lease
BATCH, INTER, PERSON = (
    policy.PRIORITIES[k] for k in ("batch", "interactive", "person")
)
TOTAL = 24_000 + policy.RESERVE_MB  # 24,000 MiB to lend


# the policy


def test_waiters_go_by_priority_then_by_when_they_asked() -> None:
    leases = [
        L(1, "a", 1, BATCH, 8_000, asked_at=0),
        L(2, "b", 2, INTER, 8_000, asked_at=5),
        L(3, "c", 3, BATCH, 8_000, asked_at=1),
        L(4, "d", 4, BATCH, 8_000, asked_at=2),
    ]
    assert policy.decide(leases, TOTAL, 0, now=10).grant == [2, 1, 3]


def test_the_first_waiter_that_does_not_fit_stops_the_line() -> None:
    leases = [
        L(1, "big", 1, INTER, 20_000, asked_at=0),
        L(2, "small", 2, BATCH, 1_000, asked_at=1),
    ]
    # 10,000 used by a process with no lease: the big one waits, so does the small
    assert policy.decide(leases, TOTAL, 10_000, now=5).grant == []
    assert policy.decide(leases, TOTAL, 0, now=5).grant == [1, 2]


def test_a_waiter_ages_up_to_interactive_and_never_to_person() -> None:
    w = L(1, "a", 1, BATCH, 1, asked_at=0)
    assert policy.effective(w, policy.AGE_S - 1) == BATCH
    assert policy.effective(w, policy.AGE_S) == INTER
    assert policy.effective(w, 10 * policy.AGE_S) == INTER
    assert policy.effective(L(2, "p", 2, PERSON, 1, asked_at=0), 0) == PERSON


def test_a_held_lease_counts_what_it_declared_for_as_long_as_it_holds() -> None:
    """A server that loads its models when first asked uses little for hours:
    its card is not handed to another (InvokeAI beside prax, 2026-12-15)."""
    held = L(1, "invokeai", 11, PERSON, 20_000, asked_at=0, granted_at=100)
    waiter = L(2, "vision", 22, BATCH, 20_000, asked_at=200)
    # the driver says what each process uses: the server's 450 MiB
    for now in (110, 100_000):
        d = policy.decide([held, waiter], TOTAL, 450, now, use={11: 450})
        assert d.grant == []
    # without the driver's list, the declarations are the floor of the use
    assert policy.decide([held, waiter], TOTAL, 450, now=100_000).grant == []


def test_a_holder_using_more_than_it_declared_counts_what_it_uses() -> None:
    held = L(1, "a", 11, BATCH, 4_000, asked_at=0, granted_at=0)
    waiter = L(2, "b", 22, BATCH, 12_000, asked_at=1)
    # 14,000 used by the holder: 10,000 left, too few
    assert policy.decide([held, waiter], TOTAL, 14_000, 5, use={11: 14_000}).grant == []
    # 6,000 used: 4,000 of its own and 2,000 of a process with no lease
    assert policy.decide([held, waiter], TOTAL, 6_000, 5, use={11: 4_000}).grant == [2]
    # a process with no lease counts in full beside a holder not yet allocated
    ghost = policy.decide([held, waiter], TOTAL, 10_000, 5, use={11: 0})
    assert ghost.grant == []


def test_only_a_preemptable_holder_of_lower_priority_is_asked_to_yield() -> None:
    old = 1_000.0
    leases = [
        L(1, "train", 1, BATCH, 12_000, asked_at=0, granted_at=0, preemptable=True),
        L(2, "server", 2, BATCH, 10_000, asked_at=0, granted_at=0),
        L(3, "ask", 3, INTER, 12_000, asked_at=old),
    ]
    d = policy.decide(leases, TOTAL, 22_000, now=old + 1)
    assert d.grant == [] and d.ask_yield == [1]
    # asked once only
    asked = [dataclasses.replace(leases[0], yield_asked_at=old), *leases[1:]]
    assert policy.decide(asked, TOTAL, 22_000, now=old + 2).ask_yield == []
    # a waiter of the holder's own priority asks nobody
    same = [*leases[:2], L(3, "batch", 3, BATCH, 12_000, asked_at=old)]
    assert policy.decide(same, TOTAL, 22_000, now=old + 1).ask_yield == []


def test_a_holder_not_yet_allocated_frees_what_it_declared() -> None:
    leases = [
        L(1, "train", 1, BATCH, 16_000, asked_at=0, granted_at=10, preemptable=True),
        L(2, "ask", 2, PERSON, 16_000, asked_at=20),
    ]
    # allocated or not, the trainer's 16,000 are what stopping it frees
    for used in (0, 16_000):
        got = policy.decide(leases, TOTAL, used, 30, use={1: used})
        assert got.ask_yield == [1]


def test_a_holder_over_its_declaration_frees_what_it_uses() -> None:
    """prax's llama-server on hrnkste, 2026-12-16: 14,900 MiB declared, 17,130
    used; credited with the 14,900, it was never asked and the line stood."""
    held = L(1, "a", 11, BATCH, 14_900, 0, granted_at=0, preemptable=True)
    waiter = L(2, "b", 12, BATCH, 22_500, asked_at=0)
    now = policy.AGE_S

    def asked(leases: list[L], use: dict[int, int] | None) -> list[int]:
        return policy.decide(leases, 24_564, 17_140, now, use=use).ask_yield

    assert asked([held, waiter], {11: 17_130}) == [1]
    # the driver does not say who uses what: only the declaration is known
    assert asked([held, waiter], None) == []
    # a pid's second lease, not preemptable, may be what uses the rest
    other = L(3, "c", 11, BATCH, 100, 0, granted_at=0)
    assert asked([held, other, waiter], {11: 17_130}) == []


def test_nobody_is_asked_to_yield_when_it_would_not_make_room() -> None:
    leases = [
        L(1, "train", 1, BATCH, 4_000, asked_at=0, granted_at=0, preemptable=True),
        L(2, "ask", 2, PERSON, 20_000, asked_at=10),
    ]
    # 18,000 used, 4,000 of it the trainer's: stopping it leaves 10,000 short
    assert policy.decide(leases, TOTAL, 18_000, now=11).ask_yield == []


def test_an_unknown_priority_is_refused() -> None:
    with pytest.raises(ValueError, match="one of background"):
        policy.priority_of("urgent")


# the table


class Card:
    def __init__(self, used: int = 0) -> None:
        self.used = used

    def __call__(self) -> tuple[int, int]:
        return TOTAL, self.used


def test_a_lease_is_granted_released_and_swept_with_its_process(tmp_path: Path) -> None:
    b = Broker(tmp_path, Card())
    first = b.ask("one", 16_000)
    second = b.ask("two", 16_000)
    b.step()
    got = {lease.id: lease.held for lease in b.leases()}
    assert got == {first: True, second: False}
    b.release(first)
    b.step()
    assert [lease.id for lease in b.leases() if lease.held] == [second]
    # a lease whose process is gone is swept by the next look
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    b.ask("ghost", 100, pid=gone.pid)
    b.step()
    assert [lease.name for lease in b.leases()] == ["two"]


def test_status_does_not_show_a_holder_that_exited(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    b = Broker(tmp_path, Card())
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    b.ask("vision", 100, pid=gone.pid)
    b.step()
    gone.wait()
    assert cli.main(["status"], b) == 0
    assert "vision" not in capsys.readouterr().out
    assert b.leases() == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_a_step_reads_what_each_holder_uses_from_the_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lazy server's case through the table: its process below the
    lease uses 450 MiB of the 20,000 it declared, and the second waits."""
    sleep = [sys.executable, "-c", "import time; time.sleep(30)"]
    below, other = subprocess.Popen(sleep), subprocess.Popen(sleep)
    try:
        apps = tmp_path / "apps.py"
        apps.write_text(f"print('{below.pid}, 450')")
        monkeypatch.setenv("GPULEASE_SMI_APPS", f"{sys.executable} {apps}")
        b = Broker(tmp_path, Card(used=450), processes=card.processes)
        first = b.ask("invokeai", 20_000, "person")  # this process, above `below`
        b.step()
        second = b.ask("vision", 20_000, pid=other.pid)
        later = b.clock() + 3_600
        b.clock = lambda: later
        b.step()
        held = {lease.id for lease in b.leases() if lease.held}
        assert held == {first} and second not in held
    finally:
        for p in (below, other):
            p.kill()
            p.wait()


def test_a_lease_that_could_never_fit_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="to lend"):
        Broker(tmp_path, Card()).ask("huge", TOTAL)


def test_a_lease_raised_while_it_holds_is_no_longer_asked_to_yield(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server leased at batch answers a person for a while: raised to
    interactive, an interactive waiter no longer has it stopped, and a
    request to yield it already had is taken back."""
    card = Card()
    b = Broker(tmp_path, card)
    server = b.ask("server", 20_000, "batch", preemptable=True)
    b.step()
    card.used = 20_000
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        b.ask("chat", 8_000, "interactive", pid=child.pid)
        b.step()
        assert b.get(server).yield_asked_at is not None  # type: ignore[union-attr]
        assert cli.main(["priority", str(os.getpid()), "interactive"], b) == 0
        held = b.get(server)
        assert held is not None and held.priority == INTER
        assert held.yield_asked_at is None
        b.step()
        assert b.get(server).yield_asked_at is None  # type: ignore[union-attr]
        # set again to what it is: nothing changes
        assert b.set_priority(os.getpid(), "interactive") == 0
    finally:
        child.kill()
        child.wait()
    assert cli.main(["priority", str(child.pid), "batch"], b) == 1
    assert "no lease of pid" in capsys.readouterr().err
    with pytest.raises(ValueError, match="priority"):
        b.set_priority(os.getpid(), "urgent")


def test_a_with_block_waits_for_room_and_gives_it_back(tmp_path: Path) -> None:
    card = Card(used=20_000)
    b = Broker(tmp_path, card)
    with (
        pytest.raises(TimeoutError),
        client.lease("x", 8_000, broker=b, timeout_s=0.2, poll_s=0.05),
    ):
        pass
    assert b.leases() == []
    card.used = 0
    with client.lease("x", 8_000, broker=b, poll_s=0.05) as held:
        assert [lease.held for lease in b.leases()] == [True]
        assert not held.should_yield()
    assert b.leases() == []


# the command


def test_gpu_run_runs_the_command_on_the_card_and_returns_its_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPULEASE_CARD", "1")
    b = Broker(tmp_path, Card())
    out = tmp_path / "env"
    code = (
        "import os, sys; open(sys.argv[1], 'w').write("
        "os.environ['CUDA_VISIBLE_DEVICES']); sys.exit(3)"
    )
    rc = cli.main(
        ["run", "--vram", "2G", "--", sys.executable, "-c", code, str(out)], b
    )
    assert rc == 3 and out.read_text() == "1"
    assert b.leases() == []
    assert cli.main(["status"], b) == 0
    assert "no leases" in capsys.readouterr().out


def test_status_json_is_the_contract_for_a_watcher(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    b = Broker(tmp_path, Card(used=20_000))
    b.ask("server", 8_000, "interactive", preemptable=True)
    assert cli.main(["status", "--json"], b) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["total_mb"] == TOTAL and got["used_mb"] == 20_000
    [lease] = got["leases"]
    assert lease["name"] == "server" and lease["pid"] == os.getpid()
    assert lease["priority"] == "interactive" and lease["vram_mb"] == 8_000
    assert lease["held"] is False and lease["preemptable"] is True
    assert lease["yield_asked"] is False and lease["granted_at"] is None
    assert got["unleased"] == []  # a stand-in card lists no processes


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_status_names_what_is_on_the_card_without_a_lease(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease that cannot fit beside memory no lease holds waits for ever;
    status says whose memory that is (marker's orphans, 2026-12-03)."""
    below = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        apps = tmp_path / "apps.py"
        apps.write_text(f"print('{below.pid}, 3000'); print('1, 1849')")
        monkeypatch.setenv("GPULEASE_SMI_APPS", f"{sys.executable} {apps}")
        b = Broker(tmp_path, Card(used=4_849), processes=card.processes)
        b.ask("server", 3_000)  # this process: the first app is below it
        assert cli.main(["status", "--json"], b) == 0
        got = json.loads(capsys.readouterr().out)
        assert got["unleased"] == [{"pid": 1, "used_mb": 1849}]
        assert cli.main(["status"], b) == 0
        assert "not under a lease: pid 1 (1849 MiB)" in capsys.readouterr().out
    finally:
        below.kill()
        below.wait()


def test_sizes_and_spans() -> None:
    assert cli.size_mb("14G") == 14_336 and cli.size_mb("800M") == 800
    assert cli.size_mb("2GiB") == 2_048 and cli.size_mb("512") == 512
    assert cli.span_s("2h") == 7_200 and cli.span_s("90") == 90


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="signals, /proc")
def test_a_preemptable_job_is_signalled_and_queued_again(tmp_path: Path) -> None:
    """A trainer holds the card with --preemptable --requeue; a person's
    lease needs it; the trainer gets USR1, saves, exits, waits for the
    person and runs again."""
    env = {
        **os.environ,
        "GPULEASE_DIR": str(tmp_path),
        "GPULEASE_SMI": f"{sys.executable} {tmp_path / 'smi.py'}",
        "PYTHONPATH": str(ROOT),
    }
    # the card's use: what the leases granted, as a stand-in for the driver
    (tmp_path / "smi.py").write_text(
        textwrap.dedent(f"""
            import sqlite3
            con = sqlite3.connect({str(tmp_path / "leases.db")!r})
            try:
                used = con.execute(
                    "SELECT coalesce(sum(vram_mb), 0) FROM leases"
                    " WHERE granted_at IS NOT NULL"
                ).fetchone()[0]
            except sqlite3.OperationalError:  # no lease asked yet
                used = 0
            print(f"{TOTAL}, {{used}}")
        """)
    )
    runs = tmp_path / "runs"
    trainer = textwrap.dedent(f"""
        import signal, sys, time
        open({str(runs)!r}, "a").write("start\\n")
        def save(*_):
            open({str(runs)!r}, "a").write("saved\\n")
            sys.exit(0)
        signal.signal(signal.SIGUSR1, save)
        if open({str(runs)!r}).read().count("start") > 1:
            sys.exit(0)
        time.sleep(60)
    """)
    job = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gpulease",
            "run",
            "--vram",
            "16G",
            "--poll",
            "0.1",
            "--preemptable",
            "--requeue",
            "--name",
            "train",
            "--",
            sys.executable,
            "-c",
            trainer,
        ],
        env=env,
    )
    try:
        deadline = time.monotonic() + 30
        while "start" not in (runs.read_text() if runs.exists() else ""):
            assert time.monotonic() < deadline and job.poll() is None
            time.sleep(0.05)
        b = Broker(tmp_path, lambda: _smi(env))
        with client.lease("ask", 16_000, "person", broker=b, poll_s=0.1, timeout_s=30):
            assert runs.read_text().splitlines() == ["start", "saved"]
        assert job.wait(timeout=30) == 0
        assert runs.read_text().splitlines() == ["start", "saved", "start"]
    finally:
        if job.poll() is None:
            job.kill()


def _smi(env: dict[str, str]) -> tuple[int, int]:
    out = subprocess.run(
        env["GPULEASE_SMI"].split(), capture_output=True, text=True, check=True
    ).stdout
    total, used = out.split(",")
    return int(total), int(used)


def test_clients_that_open_a_new_table_at_once_all_open_it(tmp_path: Path) -> None:
    """Turning a new file to WAL is refused at once ("database is locked")
    while another connection is creating it, without the busy timeout: two
    clients starting together on a host's first lease made one of them
    fail (``gpu status`` exited 1)."""
    import threading

    failed: list[BaseException] = []
    for round_ in range(30):
        where = tmp_path / str(round_)
        start = threading.Barrier(8)

        def open_it(where: Path = where, start: threading.Barrier = start) -> None:
            start.wait()
            try:
                Broker(where, Card()).leases()
            except BaseException as exc:  # noqa: BLE001 - collected, asserted below
                failed.append(exc)

        threads = [threading.Thread(target=open_it) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not failed, failed[:1]
