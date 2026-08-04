"""Install the final excavator Phase-3 extension into pinned OpenPI."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

PINNED_COMMIT = "15a9616a00943ada6c20a0f158e3adb39df2ccac"
IMPORT_LINE = "import openpi.training.misc.student_excavator_phase3_config as student_excavator_phase3_config"
REGISTRATION_LINE = "    *student_excavator_phase3_config.get_student_excavator_phase3_configs(),"


def _copy_owned_file(source: Path, target: Path, overwrite: bool) -> None:
    if target.exists() and target.read_bytes() != source.read_bytes() and not overwrite:
        raise FileExistsError(f"{target} differs; inspect it or pass --overwrite-owned-files")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _register_config(config_path: Path) -> None:
    text = config_path.read_text(encoding="utf-8")
    original = text

    if IMPORT_LINE not in text:
        anchors = (
            "import openpi.training.misc.polaris_config as polaris_config",
            "import openpi.training.misc.roboarena_config as roboarena_config",
        )
        for anchor in anchors:
            if anchor in text:
                text = text.replace(anchor, f"{IMPORT_LINE}\n{anchor}", 1)
                break
        else:
            raise ValueError(f"cannot find config import anchor in {config_path}")

    if REGISTRATION_LINE not in text:
        anchors = (
            "    *roboarena_config.get_roboarena_configs(),",
            "    *polaris_config.get_polaris_configs(),",
        )
        for anchor in anchors:
            if anchor in text:
                text = text.replace(anchor, f"{REGISTRATION_LINE}\n{anchor}", 1)
                break
        else:
            raise ValueError(f"cannot find config registry anchor in {config_path}")

    if text != original:
        backup = config_path.with_suffix(config_path.suffix + ".physical_ai_lab.bak")
        if not backup.exists():
            shutil.copy2(config_path, backup)
        config_path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root", type=Path, required=True)
    parser.add_argument("--allow-different-commit", action="store_true")
    parser.add_argument("--overwrite-owned-files", action="store_true")
    args = parser.parse_args()

    root = args.openpi_root.resolve()
    config_path = root / "src/openpi/training/config.py"
    if not config_path.is_file():
        raise FileNotFoundError(f"not an OpenPI checkout: {root}")
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    if commit != PINNED_COMMIT and not args.allow_different_commit:
        raise ValueError(f"expected OpenPI {PINNED_COMMIT}, found {commit}")

    integration = Path(__file__).resolve().parent / "openpi_integration"
    _copy_owned_file(
        integration / "student_excavator_phase3_policy.py",
        root / "src/openpi/policies/student_excavator_phase3_policy.py",
        args.overwrite_owned_files,
    )
    _copy_owned_file(
        integration / "student_excavator_phase3_config.py",
        root / "src/openpi/training/misc/student_excavator_phase3_config.py",
        args.overwrite_owned_files,
    )
    _register_config(config_path)
    print("Installed pi05_student_excavator_phase3_lora")
    print(f"OpenPI root: {root}")
    print(f"OpenPI commit: {commit}")


if __name__ == "__main__":
    main()
