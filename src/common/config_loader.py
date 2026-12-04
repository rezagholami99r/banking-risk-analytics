"""Load project configuration and expose absolute paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    root = Path(__file__).resolve().parents[2]
    return {
        "root": root,
        "raw": root / cfg["data"]["raw_dir"],
        "processed": root / cfg["data"]["processed_dir"],
        "reports": root / cfg["reporting"]["output_dir"],
        "figures": root / cfg["reporting"]["figures_dir"],
        "db": root / cfg["database"]["sqlite_path"],
    }