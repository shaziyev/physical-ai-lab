"""Portability contracts for external model checkouts and sensor metadata."""

from __future__ import annotations

import json
from pathlib import Path

MACHINE_PATH_MARKERS = (r"C:\Lab", r"C:\NVIDIA", "C:/Lab", "/c/Lab", "/mnt/c/Lab")


def _text(repo_root: Path, relative_path: str) -> str:
    path = repo_root / relative_path
    assert path.is_file(), path
    return path.read_text(encoding="utf-8-sig")


def test_openpi_consumers_use_environment_override_and_sibling_fallback(repo_root: Path) -> None:
    files = (
        "models/mathscavator9000/student_vla_pi05/eval.py",
        "models/mathscavator9000/student_vla_pi05/collect_clearance_dagger.py",
        "models/mathscavator9000/student_vla_pi05/diagnose_checkpoint_actions.py",
        "models/mathscavator9000/student_vla_pi05/readiness.py",
        "models/mathscavator9000/student_vla_pi05/preserve_checkpoints.sh",
        "models/mathscavator9000/student_vla_pi05/validate_wsl.sh",
        "models/komatsu_hd785/autovla_truck/run_three_cycle_excavator_vla.py",
    )
    for relative_path in files:
        content = _text(repo_root, relative_path)
        assert "OPENPI_ROOT" in content, relative_path
        assert 'parent / "openpi"' in content or "pwd)/openpi}" in content, relative_path
        assert not any(marker in content for marker in MACHINE_PATH_MARKERS), relative_path


def test_autovla_launchers_resolve_external_checkout_and_wsl_paths(repo_root: Path) -> None:
    files = (
        "models/komatsu_hd785/autovla_truck/run.ps1",
        "models/komatsu_hd785/autovla_truck/run_departure.ps1",
        "models/komatsu_hd785/autovla_truck/start_vla_server.ps1",
    )
    for relative_path in files:
        content = _text(repo_root, relative_path)
        assert "AUTOVLA_ROOT" in content, relative_path
        assert "autovla_experiment" in content, relative_path
        assert "wslpath" in content, relative_path
        assert not any(marker in content for marker in MACHINE_PATH_MARKERS), relative_path


def test_runtime_launchers_do_not_embed_workstation_paths(repo_root: Path) -> None:
    files = (
        "models/komatsu_hd785/autovla_truck/run_closed_loop.ps1",
        "models/komatsu_hd785/autovla_truck/run_full_site_episode.ps1",
        "models/komatsu_hd785/autovla_truck/run_full_site_episode_60hz.ps1",
        "models/komatsu_hd785/autovla_truck/run_three_cycles.ps1",
        "models/mathscavator9000/student_bc_transformer/run_production_no_cosmos.ps1",
        "models/mathscavator9000/student_vla_pi05/convert_clearance_wsl.sh",
        "models/mathscavator9000/student_vla_pi05/evaluate_phase3_checkpoints.ps1",
        "models/mathscavator9000/student_vla_pi05/record_phase3_hud.sh",
        "models/mathscavator9000/student_vla_pi05/screen_phase3.sh",
        "tools/assets/render/isaac_material_views.py",
        "tools/assets/render/isaac_physics_views.py",
    )
    for relative_path in files:
        content = _text(repo_root, relative_path)
        assert not any(marker in content for marker in MACHINE_PATH_MARKERS), relative_path


def test_sensor_mount_metadata_contains_no_workstation_provenance_paths(repo_root: Path) -> None:
    relative_path = "robots/mathscavator9000/sensor_mount.json"
    content = _text(repo_root, relative_path)
    payload = json.loads(content)
    assert "source" not in payload
    assert "source_capture" not in payload
    assert not any(marker in content for marker in MACHINE_PATH_MARKERS)
