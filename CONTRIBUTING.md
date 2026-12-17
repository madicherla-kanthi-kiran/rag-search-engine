# Contributing

Thanks for looking at the code. This project values readable
implementations and honest numbers over feature count.

## Setup

```bash
pip install numpy pytest
python -m pytest tests -q
python scripts/benchmark.py
```

Or use the Makefile: `make test`, `make bench`, `make demo`.

## Ground rules

- **Original code only.** Learn patterns from public projects, write
  your own implementation, respect licences.
- **Measured numbers only.** If a change claims a speedup or a recall
  improvement, include the script output that shows it. Benchmarks in
  the README must be rerun, not edited by hand.
- **Tests with every change.** New behaviour needs a test that fails
  without it. Bug fixes need a regression test.
- **State limits plainly.** If a feature trades accuracy for speed or
  memory, say so in the docstring and in `docs/FAILURE_MODES.md`.
- **Keep dependencies at numpy.** The standard library plus numpy is
  a feature. Propose new dependencies in an issue first.

## Style

- Python 3.10+, type hints on public functions, docstrings that explain
  why, not just what.
- Small modules with one job each; `core.py` stays framework-free.
- Commit messages in plain imperative style: "Add query cache",
  "Fix chunk overlap at document end".

## Pull requests

Describe the change, the test evidence and any benchmark movement.
Small, single-purpose pull requests get reviewed fastest.
