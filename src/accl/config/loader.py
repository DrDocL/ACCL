import os
import re
from pathlib import Path
import tomllib


def _expand_env(value: str) -> str:
    def _replace(match):
        var = match.group(1)
        return os.environ.get(var, "")

    return re.sub(r"\$(\w+)", _replace, value)


def _expand_values(obj):
    if isinstance(obj, str):
        return _expand_env(obj)
    if isinstance(obj, dict):
        return {k: _expand_values(v) for k, v in obj.items()}
    return obj


def load_toml(path: Path) -> dict:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    return _expand_values(raw)
