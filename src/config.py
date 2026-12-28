from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def get_hoa_index_config_path() -> Path:
    """
    Resolve the HOA indexing config file path.

    Priority:
      1) HOA_INDEX_CONFIG env var
      2) conf/local/hoa_index.yml (repo-relative)
    """
    env_path = os.getenv("HOA_INDEX_CONFIG")
    if env_path:
        return Path(env_path)

    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "conf" / "local" / "hoa_index.yml"


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}
