"""Trusted-channels configuration and matching helpers for `ytsift`.

Stores user-curated channel names in `~/.config/ytsift/trusted_channels.json`
(overridable via `YTSIFT_TRUSTED_CHANNELS` or `--trusted-file`). Starts empty by
default so no channels are hardcoded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def resolve_trusted_path(trusted_file: str | Path | None = None) -> Path:
    if trusted_file is not None:
        return Path(trusted_file)
    env_path = os.environ.get("YTSIFT_TRUSTED_CHANNELS")
    if env_path:
        return Path(env_path)
    return Path.home() / ".config" / "ytsift" / "trusted_channels.json"


def normalize_channel_name(name: str | None) -> str:
    raw = (name or "").strip()
    if raw.startswith("@"):
        raw = raw[1:]
    return " ".join(raw.lower().split())


def load_trusted_channels(
    trusted_file: str | Path | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    """Load deduplicated trusted channel names from config plus any per-run extras."""
    path = resolve_trusted_path(trusted_file)
    loaded: list[str] = []
    if path.exists():
        try:
            raw = path.read_text(encoding="utf-8").strip()
            if raw:
                if raw.startswith("[") or raw.startswith("{"):
                    data = json.loads(raw)
                    items = data if isinstance(data, list) else data.get("channels", [])
                    if isinstance(items, list):
                        loaded.extend(str(x).strip() for x in items if str(x).strip())
                else:
                    for line in raw.splitlines():
                        clean = line.strip()
                        if clean and not clean.startswith("#"):
                            loaded.append(clean)
        except (OSError, ValueError, TypeError):
            pass

    if extra:
        loaded.extend(str(x).strip() for x in extra if str(x).strip())

    seen: set[str] = set()
    unique: list[str] = []
    for ch in loaded:
        norm = normalize_channel_name(ch)
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(ch)
    return unique


def save_trusted_channels(channels: list[str], trusted_file: str | Path | None = None) -> Path:
    """Atomically write the trusted-channels JSON config file."""
    path = resolve_trusted_path(trusted_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    clean: list[str] = []
    for ch in channels:
        s = str(ch).strip()
        norm = normalize_channel_name(s)
        if norm and norm not in seen:
            seen.add(norm)
            clean.append(s)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"channels": clean}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def add_trusted_channel(name: str, trusted_file: str | Path | None = None) -> tuple[bool, list[str]]:
    clean_name = name.strip()
    norm = normalize_channel_name(clean_name)
    if not norm:
        return False, load_trusted_channels(trusted_file)
    current = load_trusted_channels(trusted_file)
    if any(normalize_channel_name(c) == norm for c in current):
        return False, current
    updated = [*current, clean_name]
    save_trusted_channels(updated, trusted_file)
    return True, updated


def remove_trusted_channel(name: str, trusted_file: str | Path | None = None) -> tuple[bool, list[str]]:
    norm = normalize_channel_name(name)
    current = load_trusted_channels(trusted_file)
    updated = [c for c in current if normalize_channel_name(c) != norm]
    if len(updated) == len(current):
        return False, current
    save_trusted_channels(updated, trusted_file)
    return True, updated


def is_trusted_channel(channel: str | None, trusted_channels: list[str] | set[str]) -> bool:
    norm = normalize_channel_name(channel)
    if not norm or not trusted_channels:
        return False
    return any(normalize_channel_name(t) == norm for t in trusted_channels)
