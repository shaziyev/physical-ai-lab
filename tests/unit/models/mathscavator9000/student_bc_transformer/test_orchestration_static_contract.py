"""Static safeguards for simulator-bound orchestration order."""

from __future__ import annotations

from pathlib import Path


def test_student_rollout_entry_points_reserve_the_episode_margin(repo_root: Path) -> None:
    root = repo_root / "models" / "mathscavator9000" / "student_bc_transformer"
    for name in ("collect.py", "eval.py", "record_teacher_multicam.py"):
        source = (root / name).read_text(encoding="utf-8")
        assert "episode_length_s(args_cli.horizon_s)" in source, name


def test_collection_isolates_teacher_rng_before_sensor_capture(repo_root: Path) -> None:
    source = (repo_root / "models" / "mathscavator9000" / "student_bc_transformer" / "collect.py").read_text(
        encoding="utf-8"
    )
    loop = source[source.index("for _step in range(horizon_steps):") :]
    sensor_capture = loop.index("sensors = student_sensor_observations")
    assert loop.index("clean_canonical_action =") < sensor_capture
    assert loop.index("teacher_rng_state = capture_torch_rng_state()") < sensor_capture


def test_evaluation_reseeds_before_every_checkpoint_load(repo_root: Path) -> None:
    source = (repo_root / "models" / "mathscavator9000" / "student_bc_transformer" / "eval.py").read_text(
        encoding="utf-8"
    )
    function = source[source.index("def _evaluate_checkpoint") :]
    assert function.index("torch.manual_seed(args_cli.seed)") < function.index("FileUtils.policy_from_checkpoint")
