"""Portable data path alias resolution."""

from __future__ import annotations

import json
import os
from pathlib import Path

from humaniom.utils.env import get_project_env


_TRUE_VALUES = {"1", "true", "yes", "on"}
_ALIAS_LOGGED: set[tuple[str, str, str]] = set()

def parse_path_aliases(raw: str | None) -> list[tuple[str, str]]:
    text = str(raw or "").strip()
    if not text:
        return []

    pairs: list[tuple[str, str]] = []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        pairs.extend((str(source), str(target)) for source, target in parsed.items())
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and "from" in item and "to" in item:
                pairs.append((str(item["from"]), str(item["to"])))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((str(item[0]), str(item[1])))
    else:
        for item in text.replace(";", ",").split(","):
            if "=" not in item:
                continue
            source, target = item.split("=", 1)
            pairs.append((source.strip(), target.strip()))

    aliases: list[tuple[str, str]] = []
    for source, target in pairs:
        if source and target:
            aliases.append((_normalize_path(source), _normalize_path(target)))
    return aliases


def configured_path_aliases() -> list[tuple[str, str]]:
    aliases: list[tuple[str, str]] = []
    aliases.extend(parse_path_aliases(get_project_env("DATA_PATH_ALIASES")))
    aliases.sort(key=lambda pair: len(pair[0]), reverse=True)
    return aliases


def resolve_portable_path(
    value: str | os.PathLike[str] | None,
    *,
    log_prefix: str | None = None,
) -> str | None:
    if value is None:
        return None
    raw_path = str(value)
    if not raw_path or raw_path.startswith(("http://", "https://", "s3://", "gs://")):
        return raw_path

    expanded = os.path.expanduser(os.path.expandvars(raw_path))
    if Path(expanded).exists():
        return raw_path
    aliases_disabled = str(
        get_project_env("DISABLE_DATA_PATH_ALIASES", "") or ""
    ).strip().lower()
    if aliases_disabled in _TRUE_VALUES:
        return raw_path

    abs_path = os.path.abspath(expanded)
    for source, target in configured_path_aliases():
        if abs_path != source and not abs_path.startswith(source + os.sep):
            continue
        suffix = abs_path[len(source):]
        candidate = target + suffix
        if not Path(candidate).exists():
            continue
        if log_prefix:
            _log_alias(log_prefix, source=source, target=target, resolved=candidate)
        return candidate
    return raw_path


def _normalize_path(value: str) -> str:
    return os.path.abspath(os.path.expanduser(os.path.expandvars(str(value)))).rstrip(os.sep)


def _log_alias(prefix: str, *, source: str, target: str, resolved: str) -> None:
    key = (str(prefix), str(source), str(target))
    if key in _ALIAS_LOGGED:
        return
    _ALIAS_LOGGED.add(key)
    print(
        f"{prefix} source={source} target={target} resolved={resolved}",
        flush=True,
    )
