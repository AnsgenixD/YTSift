"""Structured JSONL event logger for `ytsift`.

Always records `time`, `pid`, `video_id`, `step`, `status`, and `error` (plus optional
`elapsed_ms` and `detail`) to `~/.cache/ytsift/events.jsonl` (overridable via
`YTSIFT_LOG_PATH` or `--log-path`). Writes persist even when `-q` silences `stderr`,
while never writing anything to `stdout`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading

_LOG_LOCK = threading.Lock()
_MAX_LOG_BYTES = 5 * 1024 * 1024  # 5 MiB simple rotation threshold


def resolve_log_path(log_path: str | Path | None = None) -> Path:
    if log_path is not None:
        return Path(log_path)
    env_path = os.environ.get("YTSIFT_LOG_PATH")
    if env_path:
        return Path(env_path)
    return Path.home() / ".cache" / "ytsift" / "events.jsonl"


def _format_error(error: BaseException | str | None) -> str | None:
    if error is None:
        return None
    if isinstance(error, BaseException):
        msg = " ".join(str(error).split())[:300]
        return f"{type(error).__name__}: {msg}" if msg else type(error).__name__
    text = " ".join(str(error).split())[:300]
    return text or None


def log_event(
    *,
    step: str,
    status: str,
    video_id: str | None = None,
    error: BaseException | str | None = None,
    elapsed_ms: float | None = None,
    detail: str | None = None,
    log_path: str | Path | None = None,
) -> dict:
    """Append one structured JSONL event record and return it."""
    record: dict = {
        "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "pid": os.getpid(),
        "video_id": video_id,
        "step": step,
        "status": status,
        "error": _format_error(error),
    }
    if elapsed_ms is not None:
        record["elapsed_ms"] = round(float(elapsed_ms), 2)
    if detail:
        record["detail"] = str(detail)[:300]

    target = resolve_log_path(log_path)
    line = json.dumps(record, ensure_ascii=False)
    try:
        with _LOG_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                if target.exists() and target.stat().st_size >= _MAX_LOG_BYTES:
                    os.replace(target, target.with_suffix(target.suffix + ".old"))
            except OSError:
                pass
            with open(target, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError:
        pass
    return record
