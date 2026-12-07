"""YAML configuration with inheritance (``base:`` key) and command-line overrides.

Example: ``configs/distilbert_advtrain.yaml`` contains ``base: distilbert.yaml`` and only
the keys that change. Overrides use dotted keys: ``--set train.lr=3e-5 model.max_len=64``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a config file, resolving ``base:`` recursively and applying ``key=value`` overrides."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        parent = load_config(path.parent / cfg.pop("base"))
        cfg = deep_merge(parent, cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse_value(raw)
    return cfg


def _parse_value(raw: str) -> object:
    """Parse an override value: YAML types ("true", "[3,4]", "64"), plus "3e-5" as a float
    (plain PyYAML reads exponent notation without a dot as a string)."""
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value
