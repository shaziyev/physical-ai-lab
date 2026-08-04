# Tests

The suite is organized by responsibility and runtime dependency:

| Area | Purpose | Runtime |
|---|---|---|
| [`unit/`](unit/README.md) | Dependency-light behavior of one module or package. | Ordinary Python by default. |
| [`contracts/`](contracts/README.md) | Interfaces shared across robots, datasets, pipelines, and models. | Ordinary Python; committed samples only. |
| [`integration/`](integration/README.md) | Browser, policy-inference, and USD integration boundaries. | Depends on the selected integration suite. |
| [`sim/`](sim/README.md) | Reserved for short headless Isaac Sim/PhysX smoke tests. | Isaac Sim Python and a supported GPU. |

The linked README in each test-bearing folder lists its exact test cases.
Parameterized functions show their value matrix and count as one pytest case
per value.

## Fast public suite

Install the small test dependency set, then run tests that do not need Torch,
OpenCV, USD, a simulator, full artifacts, or the intentionally slow regression:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests\unit tests\contracts -m "not requires_torch and not requires_opencv and not slow" -q
```

Tests requiring an optional dependency use an explicit marker and either fail
normally when that dependency is expected or skip with a precise reason when
it is absent. A missing committed inspection sample is always a failure.

## Full offline suite

With `isaaclab.bat` available on `PATH`, the validated Isaac Sim environment
supplies Torch, TorchVision, OpenCV, and `pxr` without launching the simulator:

```powershell
isaaclab.bat -p -m pytest tests -m "not sim and not artifact_full" -q
```

Useful focused runs:

```powershell
python -m pytest tests\integration\browser -q
isaaclab.bat -p -m pytest tests\integration\usd -q
isaaclab.bat -p -m pytest tests -m slow -q
```

`--strict-config` and `--strict-markers` are enabled in `pyproject.toml`, so a
misspelled marker or invalid pytest setting fails instead of silently changing
coverage.
