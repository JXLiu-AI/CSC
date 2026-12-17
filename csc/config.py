"""Protocol settings shared by the evaluator and offline log verification."""

import json
from pathlib import Path
from types import SimpleNamespace

from .dependencies import ROOT

REFERENCE_PATH = ROOT / "configs/table1.json"
# The first release used these fixed values without logging them.
LEGACY_DEFAULTS = {
    "warmup_steps": 5,
    "sacu_temperature": 0.1,
    "sharpen_temperature": 0.5,
}


def normalize_config(config):
    if not isinstance(config, dict):
        raise TypeError("Expected a configuration object")
    if LEGACY_DEFAULTS.keys().isdisjoint(config):
        return {**LEGACY_DEFAULTS, **config}
    missing = LEGACY_DEFAULTS.keys() - config.keys()
    if missing:
        raise ValueError(f"Missing settings: {', '.join(sorted(missing))}")
    return config


def load_config(path: Path = REFERENCE_PATH):
    return SimpleNamespace(**normalize_config(json.loads(path.read_text())))
