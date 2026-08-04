"""Build or verify the public Komatsu HD785 articulation asset."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from robots.komatsu_hd785.rig_builder import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
