"""Tiny YAML config loader with `extends:` and dotted CLI overrides (key.sub=value)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if "extends" in cfg:
        base = load_config(path.parent / cfg.pop("extends"))
        cfg = _merge(base, cfg)
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(raw)
    return cfg
