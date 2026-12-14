# Contributing

Thanks for looking. This is research code attached to a paper, so the bar is a
little different from a general-purpose library: **a change must not silently
alter a number the paper reports.**

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pre-commit-style notebook hook:
nbstripout --install          # keeps notebook outputs out of commits
```

`ffmpeg` and `ffprobe` must be on `PATH`.

## Before you open a pull request

```bash
ruff check ldf scripts tests
black ldf scripts tests
pytest -q
python scripts/smoke_test.py
```

All four must pass. CI runs the same things plus a torch-free install, so a
change that makes `import ldf` pull in PyTorch will fail even if it passes
locally.

## The rules that are specific to this repository

**1. Notebooks are committed without outputs.** `nbstripout --install` sets up
the filter. CI rejects a notebook with stored outputs. Outputs make diffs
unreadable and can leak absolute paths from your machine.

**2. If you change a reported number, change the paper too.** The parameter
counts, the split proportions and the calibration behaviour are asserted in
`tests/test_package.py` precisely so this cannot happen by accident. If a test
like `test_litedf_parameter_count` fails, that is the test working. Do not edit
the expected value without also updating `paper/` and `docs/RESULTS.md`.

**3. Never swallow an exception from a detector or a worker.** This cost the
project 53 % of its dataset once. If you must catch, count it and surface it:

```python
# no
except Exception:
    boxes = None

# yes
except Exception as exc:
    self.n_errors += 1
    if self.first_error is None:
        self.first_error = repr(exc)
    boxes = None
```

**4. Anything that changes shard contents is fingerprinted.** If you add a
setting to `Config` that affects what lands in an `.npz`, add it to the
fingerprint. If it is a runtime setting (worker count, device), keep it out.
`tests/test_package.py` checks both directions.

**5. Don't relax a constraint to make something succeed.** Cascade calibration
reports infeasibility rather than widening the band. That is a feature. If a
constraint cannot be met, the right output is "cannot be met".

**6. Report null results as nulls.** The distillation ablation found nothing,
and the repository says so. Please keep that habit.

## Reporting a bug

Include:

- the exact command or notebook cell;
- the full traceback, not the last line;
- `python scripts/verify_setup.py` output;
- `python scripts/check_install.py` output — a surprising number of reports turn
  out to be an unpatched module or a kernel started before the files changed.

If it is a preprocessing loss, please also attach the per-part retention table
from notebook 13. The open issue in this project is exactly that, and more data
on it is genuinely useful.

## Things worth doing

Named in the paper as outstanding:

- repair the worker execution context so the remaining 22.8 % of videos is
  recovered — this is the most valuable single contribution available;
- run notebooks 6.1–6.3 over five seeds so the detection and cascade figures
  carry variance estimates;
- a FLOPs counter that works on this architecture;
- real Stage-3 compliance scorers, replacing the proxies;
- ablation A1 (audio-branch contribution), which needs per-modality labels, so a
  dataset such as FakeAVCeleb;
- the adversarial gate check and the degradation sweep.

## Code style

Black at 96 columns, ruff for lint, type hints where they clarify. Comments
should say why, not what. The existing modules are the reference.
