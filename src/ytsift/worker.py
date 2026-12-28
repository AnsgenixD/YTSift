"""Background queue-draining worker for `ytsift worker`.

Drains `pending_fetches` slowly and safely:
- Shares the exact same cross-process live lock (`.live_fetch.lock`), pacing timestamp
  (`.last_fetch_ts`), and adaptive cooldown (`.block_until`) as interactive `ytsift`.
- Enforces a configurable uncapped inter-fetch gap and rolling hourly live-fetch cap.
- Never initiates YouTube or Invidious searches on its own.
- Always prioritizes the most recently requested topic first (`requested_at DESC`).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import random
import time

from .cache import (
    DB_PATH,
    NEEDS_SEARCH_VIDEO_ID,
    get_next_pending_candidate,
    init_db,
    list_pending_queries,
    load_saved_query_phrasings,
    mark_pending_video_done,
)
from .events import log_event
from .fetch import (
    _COOLDOWN_FILE,
    _LIVE_LOCK_FILE,
    _PACING_FILE,
    _STATE_DIR,
    _acquire_cross_process_live_lock_async,
    _release_cross_process_live_lock,
    fetch_one,
    is_in_cooldown,
    log as _log,
    read_last_fetch_timestamp,
    record_live_fetch_timestamp,
)

DEFAULT_WORKER_GAP_MIN = float(os.environ.get("YTSIFT_WORKER_GAP_MIN", "15.0"))
DEFAULT_WORKER_GAP_MAX = float(os.environ.get("YTSIFT_WORKER_GAP_MAX", "30.0"))
DEFAULT_WORKER_MAX_PER_HOUR = int(os.environ.get("YTSIFT_WORKER_MAX_PER_HOUR", "30"))
_WORKER_HOURLY_FILE = _STATE_DIR / ".worker_hourly.json"

_RESOLVED_STATUSES = {
    "cached",
    "fetched",
    "no_captions",
    "skipped:non_en_track",
    "cached:non_en_skip",
}


def load_hourly_hits(hourly_file: Path = _WORKER_HOURLY_FILE, now: float | None = None) -> list[float]:
    cur = time.time() if now is None else now
    cutoff = cur - 3600.0
    try:
        raw = hourly_file.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        return [float(ts) for ts in data if isinstance(ts, (int, float)) and float(ts) > cutoff]
    except (OSError, ValueError, TypeError):
        return []


def record_hourly_hit(hourly_file: Path = _WORKER_HOURLY_FILE, now: float | None = None) -> list[float]:
    cur = time.time() if now is None else now
    hits = load_hourly_hits(hourly_file=hourly_file, now=cur)
    hits.append(round(cur, 4))
    try:
        hourly_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = hourly_file.with_name(f"{hourly_file.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(hits), encoding="utf-8")
        os.replace(tmp, hourly_file)
    except OSError:
        pass
    return hits


def hourly_cap_wait_sec(
    max_per_hour: int = DEFAULT_WORKER_MAX_PER_HOUR,
    hourly_file: Path = _WORKER_HOURLY_FILE,
    now: float | None = None,
) -> float:
    """Return seconds to wait before another live fetch is permitted under the rolling hourly cap."""
    if max_per_hour <= 0:
        return 0.0
    cur = time.time() if now is None else now
    hits = load_hourly_hits(hourly_file=hourly_file, now=cur)
    if len(hits) < max_per_hour:
        return 0.0
    oldest_active = min(hits)
    return max(0.0, (oldest_active + 3600.0) - cur)


async def run_worker_async(
    gap_min: float = DEFAULT_WORKER_GAP_MIN,
    gap_max: float = DEFAULT_WORKER_GAP_MAX,
    max_per_hour: int = DEFAULT_WORKER_MAX_PER_HOUR,
    fetch_timeout: float = 6.0,
    poll_sec: float = 10.0,
    once: bool = False,
    max_items: int | None = None,
    db_path: str = DB_PATH,
    quiet: bool = False,
    pacing_file: Path | None = None,
    live_lock_file: Path | None = None,
    cooldown_file: Path | None = None,
    hourly_file: Path | None = None,
    log_path: str | Path | None = None,
) -> dict:
    """Drain `pending_fetches` one video at a time without ever creating searches on its own."""
    eff_pacing = _PACING_FILE if pacing_file is None else pacing_file
    eff_lock = _LIVE_LOCK_FILE if live_lock_file is None else live_lock_file
    eff_cooldown = _COOLDOWN_FILE if cooldown_file is None else cooldown_file
    eff_hourly = _WORKER_HOURLY_FILE if hourly_file is None else hourly_file

    init_db(db_path)
    sem = asyncio.Semaphore(1)
    processed = 0
    resolved = 0
    live_fetches = 0
    stop_reason = "running"
    visited_order: list[tuple[str, str]] = []
    skipped_transient: set[tuple[str, str]] = set()

    log_event(
        step="worker_start",
        status="ok",
        detail=f"gap={gap_min:.1f}-{gap_max:.1f}s max_per_hour={max_per_hour} once={once}",
        log_path=log_path,
    )
    _log(
        f"ytsift worker started (gap={gap_min:.1f}-{gap_max:.1f}s, max_per_hour={max_per_hour}, once={once})",
        quiet=quiet,
    )

    try:
        while True:
            if max_items is not None and processed >= max_items:
                stop_reason = "max_items"
                break

            if is_in_cooldown(cooldown_file=eff_cooldown):
                log_event(step="worker_wait", status="cooldown", log_path=log_path)
                if once:
                    stop_reason = "cooldown"
                    break
                _log(f"Worker pausing for active cooldown (checking again in {poll_sec:.0f}s)...", quiet=quiet)
                await asyncio.sleep(max(0.1, poll_sec))
                continue

            h_wait = hourly_cap_wait_sec(max_per_hour=max_per_hour, hourly_file=eff_hourly)
            if h_wait > 0.0:
                log_event(
                    step="worker_wait",
                    status="hourly_cap",
                    detail=f"wait_sec={h_wait:.1f} cap={max_per_hour}",
                    log_path=log_path,
                )
                if once:
                    stop_reason = "hourly_cap"
                    break
                _log(f"Worker hit hourly cap ({max_per_hour}/hr); waiting {min(poll_sec, h_wait):.0f}s...", quiet=quiet)
                await asyncio.sleep(max(0.1, min(poll_sec, h_wait)))
                continue

            nxt = get_next_pending_candidate(db_path=db_path, exclude=skipped_transient if once else None)
            if nxt is None:
                if once:
                    stop_reason = "empty"
                    break
                await asyncio.sleep(max(0.1, poll_sec))
                continue

            q_name, video_meta, q_lang = nxt
            vid_id = video_meta["id"]
            visited_order.append((q_name, vid_id))

            # User-requested query saved as `needs_search` during an earlier cooldown:
            # run that deferred search after cooldown using the exact same lock & pacing.
            # The worker NEVER invents queries — it only resolves user-saved `needs_search` rows.
            if video_meta.get("needs_search") or vid_id == NEEDS_SEARCH_VIDEO_ID:
                from .engine import _search_and_rank_async

                lo_gap = max(0.0, float(gap_min))
                hi_gap = max(lo_gap, float(gap_max))
                cur_last = read_last_fetch_timestamp(eff_pacing)
                if cur_last > 0.0:
                    chosen_gap = random.uniform(lo_gap, hi_gap) if hi_gap > lo_gap else lo_gap
                    wait_s = max(0.0, (cur_last + chosen_gap) - time.time())
                    if wait_s > 0.0:
                        log_event(
                            step="pacing_wait",
                            status="waiting",
                            detail=f"needs_search={q_name!r} wait_sec={wait_s:.2f}",
                            log_path=log_path,
                        )
                        await asyncio.sleep(wait_s)
                        if is_in_cooldown(cooldown_file=eff_cooldown):
                            if once:
                                stop_reason = "cooldown"
                                break
                            continue

                lock_fh = await _acquire_cross_process_live_lock_async(eff_lock)
                try:
                    if is_in_cooldown(cooldown_file=eff_cooldown):
                        if once:
                            stop_reason = "cooldown"
                            break
                        continue
                    saved_phrasings = load_saved_query_phrasings(q_name, db_path=db_path)
                    try:
                        search_res = await _search_and_rank_async(
                            query=q_name,
                            queries=saved_phrasings[1:] if len(saved_phrasings) > 1 else None,
                            topic=video_meta.get("topic"),
                            max_results=int(video_meta.get("max_results") or 12),
                            queue_only=True,
                            lang=q_lang,
                            min_views=int(video_meta.get("min_views") or 0),
                            trusted_channels=video_meta.get("trusted_channels") or None,
                            requested_at=video_meta.get("requested_at"),
                            db_path=db_path,
                            quiet=quiet,
                            pacing_file=eff_pacing,
                            live_lock_file=eff_lock,
                            cooldown_file=eff_cooldown,
                            log_path=log_path,
                        )
                    finally:
                        record_live_fetch_timestamp(pacing_file=eff_pacing)
                finally:
                    _release_cross_process_live_lock(lock_fh)

                processed += 1
                if search_res.get("search_source") == "yt-dlp":
                    live_fetches += 1
                    record_hourly_hit(hourly_file=eff_hourly)
                if search_res.get("needs_search"):
                    skipped_transient.add((q_name, vid_id))
                    if once and is_in_cooldown(cooldown_file=eff_cooldown):
                        stop_reason = "cooldown"
                        break
                else:
                    resolved += 1
                    _log(
                        f"Worker ran deferred search for {q_name!r} "
                        f"({search_res.get('candidates_searched', 0)} candidates queued)",
                        quiet=quiet,
                    )
                continue

            result_v = await fetch_one(
                video_meta,
                sem,
                fetch_timeout=fetch_timeout,
                db_path=db_path,
                quiet=quiet,
                skip_live_youtube=False,
                english_only=(q_lang == "en"),
                fetch_gap_min=gap_min,
                fetch_gap_max=gap_max,
                pacing_file=eff_pacing,
                live_lock_file=eff_lock,
                cooldown_file=eff_cooldown,
                log_path=log_path,
            )
            status = str(result_v.get("fetch_status") or "")
            processed += 1

            # Count any actual live YouTube request against the rolling hourly cap
            if status in ("fetched", "no_captions", "skipped:non_en_track") or (
                status.startswith("transient:") and status != "transient:Cooldown"
            ):
                live_fetches += 1
                record_hourly_hit(hourly_file=eff_hourly)

            if status in _RESOLVED_STATUSES:
                rem = mark_pending_video_done(q_name, vid_id, db_path=db_path)
                resolved += 1
                _log(f"Worker resolved [{vid_id}] for {q_name!r} ({status}; {rem} pending left)", quiet=quiet)
            elif status in ("transient:IpBlocked", "transient:RequestBlocked", "transient:Cooldown"):
                log_event(
                    step="worker_blocked",
                    status=status,
                    video_id=vid_id,
                    detail=f"query={q_name!r}",
                    log_path=log_path,
                )
                if once:
                    stop_reason = "cooldown"
                    break
            else:
                skipped_transient.add((q_name, vid_id))
    except asyncio.CancelledError:
        stop_reason = "interrupted"
        raise
    finally:
        log_event(
            step="worker_stop",
            status=stop_reason,
            detail=f"processed={processed} resolved={resolved} live_fetches={live_fetches}",
            log_path=log_path,
        )

    return {
        "mode": "worker",
        "processed": processed,
        "resolved": resolved,
        "live_fetches": live_fetches,
        "stop_reason": stop_reason,
        "visited": visited_order,
        "remaining_pending_queries": list_pending_queries(db_path=db_path),
    }


def run_worker(**kwargs) -> dict:
    """Synchronous entry point wrapping `run_worker_async`."""
    return asyncio.run(run_worker_async(**kwargs))
