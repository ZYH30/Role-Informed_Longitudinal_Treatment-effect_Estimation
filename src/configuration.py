"""Small configuration helpers shared by experiment scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    output = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = _deep_merge(output[key], value)
        else:
            output[key] = value
    return output


def load_json_with_extends(path: Path) -> dict[str, Any]:
    """Load JSON and recursively merge an optional same-directory `extends`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    extends = payload.pop("extends", None)
    if extends is None:
        return payload
    parent = Path(str(extends))
    if not parent.is_absolute():
        parent = path.parent / parent
    return _deep_merge(load_json_with_extends(parent), payload)
