# Integration tests

Integration tests cross a process, policy-runtime, or USD-asset boundary. The
complete offline suite currently collects 38 integration cases.

| Suite | Focus | Runtime | Pytest cases | Catalog |
|---|---|---|---:|---|
| Browser teleoperation | Loopback HTTP, stream state, and session behavior. | Ordinary Python with local networking. | 5 | [Cases](browser/README.md) |
| Unitree G1 policy | Included SONIC/WBC policy-array inference. | PyTorch. | 2 | [Cases](policy/README.md) |
| USD assets | Dependency locality, rig structure, and collision fidelity. | Python with `pxr`. | 31 | [Cases](usd/README.md) |

Run a focused suite from the repository root, for example:

```powershell
python -m pytest tests\integration\browser -q
isaaclab.bat -p -m pytest tests\integration\usd -q
```
