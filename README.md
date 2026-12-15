# gpulease

One GPU, several programs that want it: a model server, a training run, a
bench, a notebook. Without something between them, the second one to start
runs out of memory and crashes. gpulease is that something. Each program
asks for a lease with the memory it needs and a priority, waits until the
card has room, and gives the lease back when it ends.

It has no daemon and no dependencies: a SQLite file of leases, and
`nvidia-smi` for what the card really has free.

## Installing

Install it once per host, so every program on it uses the same `gpu`:

    uv tool install git+https://github.com/lodsb/gpulease

or `pipx install git+https://github.com/lodsb/gpulease`. It needs Python
3.11 or later and runs on Linux. Elsewhere it works, but a reused process
id is not told apart from the lease's holder.

## Running a command

    gpu run --vram 14G --priority batch --expected 2h -- python train.py

`gpu run` waits until 14 GiB are free, starts `python train.py` with
`CUDA_VISIBLE_DEVICES` set, and ends the lease when the command exits. Its
exit code is the command's.

A long job can let others go first. With `--preemptable`, it is sent
SIGUSR1 (or `--signal TERM`) when a program of higher priority needs the
card. It should save a checkpoint and exit. With `--requeue`, `gpu run`
then queues it again and restarts it when there is room.

    gpu run --vram 14G --preemptable --requeue -- python train.py --resume

A lease's priority can change while it waits or runs. A model server
leased at `batch` can be raised while it answers a person, so that a batch
job elsewhere does not have it stopped, and lowered again afterwards:

    gpu priority 12345 interactive

The pid is the one holding the lease, `gpu run`'s. Raising a lease takes
back a request to yield that it had not acted on yet.

`gpu status` shows the card's memory and who holds or waits for it. A
lease whose program has exited is cleared before it is shown.
`gpu status --json` prints the same as one JSON object, for a program that
watches the card (its fields are listed in `gpulease/cli.py`).

## From Python

```python
from gpulease.client import lease

with lease("embed", vram_mb=3_000, priority="interactive") as held:
    for batch in batches:
        run(batch)
        if held.should_yield():  # only asked of a preemptable lease
            break
```

## The rules

- Priorities, highest first: `person`, `interactive`, `batch`, `background`.
- A waiting lease rises one level for every ten minutes it waits, up to
  `interactive`. Only a person's lease is ever `person`.
- Leases are served strictly in order. If the first one does not fit, the
  ones behind it wait too, so a large job is not starved by small ones.
- Free memory is what `nvidia-smi` reports, minus what each held lease
  asked for and its programs do not use yet, minus 512 MiB kept back. A
  lease's memory stays reserved for as long as it is held, so a server
  that loads its models only when first used (an image editor, a chat
  server) keeps its room while it sits idle. Where the driver does not
  list the card's processes, each lease counts as using what it asked for.
- Only a lease started with `--preemptable` is ever asked to give the card
  back, and only for a lease of higher priority. Nothing is killed.
- A lease ends when its process ends, however it ends.

## Settings

| variable | default | what it does |
|---|---|---|
| `GPULEASE_DIR` | `$XDG_STATE_HOME/gpulease` | where `leases.db` lives |
| `GPULEASE_CARD` | `0` | the card's index, also passed as `CUDA_VISIBLE_DEVICES` |
| `GPULEASE_SMI` | `nvidia-smi …` | a command printing `total, used` in MiB |

Without an install, `python -m gpulease` from a checkout stands in for `gpu`.

## Development

    python -m pip install -e ".[dev]"
    ruff check . && ruff format --check . && mypy && pytest
