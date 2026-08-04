# Policy integration tests

The 2 collected cases run the included Unitree G1 policy arrays through the
SONIC/WBC inference boundary. They require PyTorch but do not launch Isaac Sim.

## `test_g1_policy.py`

- `test_balance_and_walk_policy_outputs_are_finite[balance]`
- `test_balance_and_walk_policy_outputs_are_finite[walk]`

Run this catalog with:

```powershell
isaaclab.bat -p -m pytest tests\integration\policy -q
```
