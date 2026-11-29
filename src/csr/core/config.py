"""YAML experiment configs with ``extends`` (plan section 9.2).

``load_config`` resolves ``extends: other.yaml`` (relative to the file) by a deep merge in which the
child wins; lists are replaced, not concatenated. ``config_hash`` is a stable hash of the resolved
dict and is part of every run id and sample/feature path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def _merge(base: dict, child: dict) -> dict:
    out = dict(base)
    for k, v in child.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"circular extends: {' -> '.join(map(str, (*_seen, path)))}")
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _merge(load_config(path.parent / parent, (*_seen, path)), raw)


def config_hash(cfg: dict, keys: tuple[str, ...] | None = None) -> str:
    """12-hex hash of the resolved config (or of the listed top-level keys only)."""
    sub = cfg if keys is None else {k: cfg[k] for k in keys}
    return hashlib.sha256(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:12]
