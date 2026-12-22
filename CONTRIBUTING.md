# Contributing

Thanks for looking. This lab has one hard rule and a few strong habits.

## The hard rule: measured, labeled, honest

- Every number in the README, docs, or notebook must come from an actual
  run (`results/eval.json` or a captured notebook output). Never type a
  metric from memory or round it into a better story.
- Synthetic data is always labeled synthetic. Ground truth is a validation
  tool, not evidence about real stores.
- Limitations are documented, not buried (see `docs/methodology.md`).

## Development setup

No installs needed — Python ≥3.10 standard library only.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v   # tests
PYTHONPATH=src python scripts/run_eval.py                # labeled eval
PYTHONPATH=src python scripts/make_notebook.py           # regenerate notebook outputs
```

## Pull requests

1. Add or update tests for any behavior change; tests must import the real
   modules (no mocking the thing under test).
2. Keep determinism: same seed + same config ⇒ identical `report_sha256`.
   CI runs the eval twice and fails on hash drift.
3. No new third-party dependencies without discussion — stdlib-only is a
   feature of this project, not an accident.
4. Update `CHANGELOG.md` and, if metrics move, regenerate `results/eval.json`,
   the notebook, and the numbers in `README.md` / `docs/results.md` from the
   new run.
5. Explain *why* in docstrings: the code is meant to teach the method, not
   just execute it.

## Good first extensions

- S-learner / X-learner / DR-learner beside the T-learner, same eval harness.
- Propensity model + IPW / doubly-robust ATE with overlap diagnostics.
- Mondrian (group-conditional) conformal by segment.
- A real-data adapter behind the same interfaces, with data provenance docs.
