# Unitree G1 unit tests

These 2 cases protect the controller-side joint and observation contracts.
Policy-array inference is covered separately by the
[policy integration catalog](../../../integration/policy/README.md).

## `test_controller.py`

- `G1HumanoidTests.test_joint_contract`
- `G1HumanoidTests.test_observation_contract`

Run this catalog with:

```powershell
python -m pytest tests\unit\robots\unitree_g1 -q
```
