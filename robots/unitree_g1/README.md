# Unitree G1 SONIC/WBC

This package makes the 29-DOF Unitree G1 available as a reusable, closed-loop
humanoid actor for the project:

- `controller.py` implements the simulation-agnostic NVIDIA GR00T/SONIC
  decoupled whole-body controller;
- `isaaclab_controller.py` provides the Isaac Lab articulation configuration
  and runtime adapter;
- `../../models/unitree_g1/sonic_wbc/balance.npz` and `walk.npz` are the two
  neural-policy exports required by the controller.

Launch Isaac Sim with `AppLauncher` before importing `isaaclab_controller`.
The smallest integration loop is:

```python
robot = Articulation(make_g1_articulation_cfg())
sim.reset()
walker = SonicWbcWalker(robot)
walker.reset()

walker.set_command(vx=0.45)
walker.on_physics_step()
robot.write_data_to_sim()
sim.step(render=False)
robot.update(sim.get_physics_dt())
```

Use `walker.stop()` to switch back to the balance policy. The repository
demonstration ramps through balance, walking, faster running, and a controlled
stop:

```powershell
isaaclab.bat -p tools\simulation\record\unitree_g1\behavior.py --device cuda:0
```

The policy files are distributed under the
[NVIDIA Open Model License](../../third_party_licenses/NVIDIA-Open-Model-License.txt).
See the model [NOTICE](../../models/unitree_g1/sonic_wbc/NOTICE) for the required
attribution. Unitree asset terms are documented with the
[USD package](../../assets/unitree_g1/README.md).
