"""Search and transcript-fetching layer for `ytsift`.

Zero-setup throttling defenses (no proxies, cookies, or paid APIs required):
1. Strict cross-process serialization (`~/.cache/ytsift/.live_fetch.lock`) plus an
   uncapped configurable gap (`5–10s` by default via `~/.cache/ytsift/.last_fetch_ts`)
   so only one live caption fetch runs at a time across all processes.
2. Immediate first-block cooldown (`~/.cache/ytsift/.block_until`): the first
   `IpBlocked` / `RequestBlocked` stops all live fetching and sets a file-locked
   cooldown (`15m -> 30m -> 60m` on repeats) that stale successes cannot clear.
3. Permanent misses (`TranscriptsDisabled`, `NoTranscriptFound`, etc.) are cached as
   `[]` / `lang="none"`; non-English skips are cached in `non_english_skips` with an
   expiry (bypassed by `--all-langs`); transient network/IP blocks are never cached.
4. Per-hop structured HTTP logging (`watch_html`, `innertube_player`, `timedtext`)
   with a shared multi-hop deadline and worker-exit-before-lock-release guarantee.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import requests
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeTranscriptApi,
)
import yt_dlp

from .cache import (
    DB_PATH,
    DEFAULT_NON_EN_SKIP_TTL_SEC,
    get_cached_non_english_skip,
    get_cached_transcript,
    has_indexed_chunks,
    index_transcript_chunks,
    init_db,
    save_cached_transcript,
    save_non_english_skip,
    update_video_metadata,
)
from .events import log_event

try:
    import fcntl
except ImportError:  # Windows fallback
    fcntl = None  # type: ignore

INVIDIOUS_BASE = os.environ.get("YTSIFT_INVIDIOUS_URL", "http://127.0.0.1:3000")
_STATE_DIR = Path.home() / ".cache" / "ytsift"
_PACING_FILE = _STATE_DIR / ".last_fetch_ts"
_LIVE_LOCK_FILE = _STATE_DIR / ".live_fetch.lock"
_COOLDOWN_FILE = _STATE_DIR / ".block_until"
DEFAULT_FETCH_GAP_MIN = float(os.environ.get("YTSIFT_FETCH_GAP_MIN", "5.0"))
DEFAULT_FETCH_GAP_MAX = float(os.environ.get("YTSIFT_FETCH_GAP_MAX", "10.0"))
# First block -> 15 min, repeat -> 30 min, further repeats -> 60 min cap
_COOLDOWN_STEPS_SEC = (900.0, 1800.0, 3600.0)
_COOLDOWN_DECAY_SEC = float(os.environ.get("YTSIFT_COOLDOWN_DECAY_SEC", "3600.0"))
_THREAD_LOCAL = threading.local()


class _FetchAbortedError(Exception):
    """Raised inside `_TimeoutSession` when an in-flight fetch is aborted/cancelled."""

PERMANENT_TRANSCRIPT_ERRORS = (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    VideoUnplayable,
    StopIteration,
)


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, file=sys.stderr)


# --- Cross-process pacing & cooldown helpers (zero user setup) ---

def _acquire_cross_process_live_lock(lock_file: Path = _LIVE_LOCK_FILE):
    """Acquire an exclusive cross-process file lock synchronously."""
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_file, "a+", encoding="utf-8")
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    return fh


async def _acquire_cross_process_live_lock_async(
    lock_file: Path = _LIVE_LOCK_FILE,
    poll_sec: float = 0.05,
):
    """Acquire an exclusive cross-process file lock without blocking threads or leaking FDs on cancel."""
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    while True:
        fh = open(lock_file, "a+", encoding="utf-8")
        if fcntl is None:
            return fh
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except BlockingIOError:
            fh.close()
            await asyncio.sleep(poll_sec)
        except BaseException:
            fh.close()
            raise


def _release_cross_process_live_lock(fh) -> None:
    if fh is None:
        return
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        fh.close()
    except OSError:
        pass


def read_last_fetch_timestamp(pacing_file: Path = _PACING_FILE) -> float:
    """Return the persisted timestamp of the last live YouTube fetch, or 0.0 if absent."""
    try:
        raw = pacing_file.read_text(encoding="utf-8").strip()
        return float(raw) if raw else 0.0
    except (OSError, ValueError):
        return 0.0


def compute_uncapped_fetch_wait(
    gap_min: float = DEFAULT_FETCH_GAP_MIN,
    gap_max: float = DEFAULT_FETCH_GAP_MAX,
    pacing_file: Path = _PACING_FILE,
    now: float | None = None,
) -> float:
    """Compute the exact remaining wait until the next live fetch slot — NO cap can shorten it."""
    lo = max(0.0, float(gap_min))
    hi = max(lo, float(gap_max))
    cur = time.time() if now is None else now
    last_ts = read_last_fetch_timestamp(pacing_file)
    if last_ts <= 0.0:
        return 0.0
    chosen_gap = random.uniform(lo, hi) if hi > lo else lo
    return max(0.0, (last_ts + chosen_gap) - cur)


def record_live_fetch_timestamp(
    pacing_file: Path = _PACING_FILE,
    now: float | None = None,
) -> None:
    """Persist the completion timestamp of the last live YouTube fetch atomically."""
    cur = time.time() if now is None else now
    try:
        pacing_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = pacing_file.with_name(f"{pacing_file.name}.{os.getpid()}.tmp")
        tmp.write_text(f"{cur:.4f}", encoding="utf-8")
        os.replace(tmp, pacing_file)
    except OSError:
        pass


def _pace_live_fetch(
    gap_min: float = DEFAULT_FETCH_GAP_MIN,
    gap_max: float = DEFAULT_FETCH_GAP_MAX,
    pacing_file: Path = _PACING_FILE,
    now: float | None = None,
) -> float:
    """Reserve the next uncapped live-fetch slot across processes (no cap can shorten wait)."""
    return compute_uncapped_fetch_wait(gap_min=gap_min, gap_max=gap_max, pacing_file=pacing_file, now=now)


def _read_cooldown_state(cooldown_file: Path = _COOLDOWN_FILE) -> tuple[float, int, float, float]:
    """Return `(until_ts, level, set_at, last_cooldown_end)` from the shared cooldown file."""
    try:
        raw = cooldown_file.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            data = json.loads(raw)
            until = float(data.get("until", 0.0))
            level = int(data.get("level", 0))
            set_at = float(data.get("set_at", 0.0))
            last_end = float(data.get("last_cooldown_end", max(until, set_at)))
            return until, level, set_at, last_end
        until = float(raw)
        return until, 1, 0.0, until
    except (OSError, ValueError, TypeError):
        return 0.0, 0, 0.0, 0.0


def _cooldown_lock_path(cooldown_file: Path) -> Path:
    return cooldown_file.with_suffix(cooldown_file.suffix + ".lock")


def is_in_cooldown(cooldown_file: Path = _COOLDOWN_FILE, now: float | None = None) -> bool:
    """Return True if a recent `IpBlocked` set a shared adaptive cooldown window."""
    until_ts, _, _, _ = _read_cooldown_state(cooldown_file)
    cur = time.time() if now is None else now
    return cur < until_ts


def _effective_cooldown_level(
    level: int,
    last_cooldown_end: float,
    now: float,
    decay_sec: float = _COOLDOWN_DECAY_SEC,
) -> int:
    """Decay repeat cooldown level by 1 step per `decay_sec` of quiet time after cooldown expiry."""
    if level <= 0 or last_cooldown_end <= 0.0 or decay_sec <= 0.0:
        return max(0, level)
    quiet_elapsed = max(0.0, now - last_cooldown_end)
    steps_decayed = int(quiet_elapsed // decay_sec)
    return max(0, level - steps_decayed)


def set_cooldown(
    seconds: float | None = None,
    cooldown_file: Path = _COOLDOWN_FILE,
    now: float | None = None,
    decay_sec: float = _COOLDOWN_DECAY_SEC,
) -> float:
    """Record an adaptive cooldown (15m -> 30m -> 60m) atomically under an exclusive lock.

    Preserves repeat level across successful fetches and decays it gradually with quiet time.
    """
    cur = time.time() if now is None else now
    cooldown_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _cooldown_lock_path(cooldown_file)
    duration = seconds if seconds is not None else _COOLDOWN_STEPS_SEC[0]
    try:
        with open(lock_path, "a+", encoding="utf-8") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            prev_until, prev_level, _, prev_last_end = _read_cooldown_state(cooldown_file)
            anchor = max(prev_until, prev_last_end)
            eff_level = _effective_cooldown_level(prev_level, anchor, cur, decay_sec=decay_sec)
            step_idx = min(len(_COOLDOWN_STEPS_SEC) - 1, eff_level)
            duration = seconds if seconds is not None else _COOLDOWN_STEPS_SEC[step_idx]
            new_until = max(prev_until, cur + duration)
            payload = {
                "until": round(new_until, 4),
                "level": min(len(_COOLDOWN_STEPS_SEC) - 1, eff_level + 1),
                "set_at": round(cur, 4),
                "last_cooldown_end": round(new_until, 4),
            }
            tmp_path = cooldown_file.with_name(f"{cooldown_file.name}.{os.getpid()}.tmp")
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_path, cooldown_file)
    except OSError:
        pass
    return duration


def clear_cooldown(
    started_at: float | None = None,
    cooldown_file: Path = _COOLDOWN_FILE,
) -> bool:
    """Clear an active cooldown window ONLY if no newer cooldown was written after `started_at`.

    Keeps the repeat `level` and `last_cooldown_end` intact so repeat blocks still escalate
    until quiet time decays the level naturally.
    """
    if not cooldown_file.exists():
        return False
    lock_path = _cooldown_lock_path(cooldown_file)
    try:
        cooldown_file.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a+", encoding="utf-8") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if not cooldown_file.exists():
                return False
            until_ts, level, set_at, last_end = _read_cooldown_state(cooldown_file)
            if started_at is not None and set_at >= started_at:
                # A newer (or simultaneous) cooldown was set while this fetch was already in flight -> keep it!
                return False
            if until_ts <= 0.0:
                return False
            payload = {
                "until": 0.0,
                "level": level,
                "set_at": round(set_at, 4),
                "last_cooldown_end": round(max(until_ts, last_end), 4),
            }
            tmp_path = cooldown_file.with_name(f"{cooldown_file.name}.{os.getpid()}.tmp")
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_path, cooldown_file)
            return True
    except OSError:
        return False


def _classify_youtube_hop(url: str) -> str:
    try:
        path = urllib.parse.urlsplit(url).path
    except ValueError:
        return "http_request"
    if "/youtubei/v1/player" in path:
        return "innertube_player"
    if "/api/timedtext" in path:
        return "timedtext"
    if path.startswith("/watch"):
        return "watch_html"
    return "http_request"


class _TimeoutSession(requests.Session):
    """`requests.Session` enforcing a shared multi-hop deadline and abort event so
    cancelled or timed-out fetches never issue another hop or hang past the deadline,
    while logging every HTTP hop (`watch_html`, `innertube_player`, `timedtext`)."""

    def __init__(
        self,
        timeout: float = 5.0,
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self._default_timeout = timeout
        self._deadline = deadline
        self._cancel_event = cancel_event

    def request(self, method: str, url: str, **kwargs):
        step = _classify_youtube_hop(url)
        vid = getattr(_THREAD_LOCAL, "current_video_id", None)
        log_path = getattr(_THREAD_LOCAL, "current_log_path", None)
        cancel_ev = self._cancel_event or getattr(_THREAD_LOCAL, "cancel_event", None)
        deadline = self._deadline if self._deadline is not None else getattr(_THREAD_LOCAL, "fetch_deadline", None)

        if cancel_ev is not None and cancel_ev.is_set():
            err = _FetchAbortedError("Fetch aborted before HTTP hop")
            log_event(step=step, status="aborted", video_id=vid, error=err, log_path=log_path)
            raise err

        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                err = TimeoutError("Per-video fetch deadline exceeded")
                log_event(step=step, status="timeout", video_id=vid, error=err, log_path=log_path)
                raise err
            kwargs["timeout"] = (min(3.0, remaining), remaining)
        else:
            kwargs.setdefault("timeout", (3.0, self._default_timeout))

        t0 = time.perf_counter()
        try:
            resp = super().request(method, url, **kwargs)
        except Exception as exc:
            log_event(
                step=step,
                status="error",
                video_id=vid,
                error=exc,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                log_path=log_path,
            )
            raise

        status_code = getattr(resp, "status_code", None)
        status = str(status_code) if status_code is not None else "unknown"
        err_msg: str | None = f"HTTP {status_code}" if isinstance(status_code, int) and status_code >= 400 else None
        if err_msg is None:
            try:
                if step == "watch_html":
                    body = resp.text or ""
                    if 'class="g-recaptcha"' in body:
                        status = "200:recaptcha"
                        err_msg = "g-recaptcha challenge in watch HTML"
                    elif 'action="https://consent.youtube.com/s"' in body:
                        status = "200:consent"
                elif step == "innertube_player":
                    data = resp.json()
                    if isinstance(data, dict):
                        playability = data.get("playabilityStatus") or {}
                        p_status = playability.get("status")
                        if p_status and p_status != "OK":
                            status = f"200:{p_status}"
                            reason = playability.get("reason") or ""
                            err_msg = f"{p_status}: {reason}".strip(": ")
            except Exception:
                pass

        log_event(
            step=step,
            status=status,
            video_id=vid,
            error=err_msg,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            log_path=log_path,
        )
        return resp


def _abort_session(session_ref: dict | None) -> None:
    if not session_ref:
        return
    sess = session_ref.get("session")
    if sess is not None:
        try:
            sess.close()
        except Exception:
            pass


def _get_ytt_api(
    timeout: float = 5.0,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[YouTubeTranscriptApi, _TimeoutSession]:
    """Create a per-fetch `_TimeoutSession` (reused across the video's 3 hops and closed cleanly)."""
    session = _TimeoutSession(timeout=timeout, deadline=deadline, cancel_event=cancel_event)
    session.headers.update({"Accept-Language": "en-US,en;q=0.9"})
    return YouTubeTranscriptApi(http_client=session), session


# --- Search backends ---

def _ytdlp_upload_timestamp(entry: dict) -> int | None:
    for key in ("timestamp", "release_timestamp"):
        value = entry.get(key)
        if isinstance(value, (int, float)):
            return int(value)
    upload_date = entry.get("upload_date")
    if isinstance(upload_date, str) and len(upload_date) == 8:
        try:
            dt = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            return None
    return None


def check_invidious_is_up(base_url: str = INVIDIOUS_BASE) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/v1/stats", timeout=1.5) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def search_with_invidious(
    query: str,
    max_results: int = 12,
    base_url: str = INVIDIOUS_BASE,
) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "type": "video"})
    url = f"{base_url}/api/v1/search?{params}"
    with urllib.request.urlopen(url, timeout=5) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    return [
        {
            "id": item["videoId"],
            "title": item.get("title") or "",
            "description": item.get("description") or "",
            "channel": item.get("author") or "",
            "duration": item.get("lengthSeconds"),
            "views": item.get("viewCount"),
            "upload_date": item.get("published"),
        }
        for item in items
        if item.get("type") == "video" and item.get("videoId")
    ][:max_results]


def search_with_ytdlp(query: str, max_results: int = 12) -> list[dict]:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)

    entries = info.get("entries") or []
    return [
        {
            "id": e.get("id"),
            "title": e.get("title") or "",
            "description": e.get("description") or "",
            "channel": e.get("channel") or e.get("uploader") or "",
            "duration": e.get("duration"),
            "views": e.get("view_count"),
            "upload_date": _ytdlp_upload_timestamp(e),
        }
        for e in entries
        if e and e.get("id")
    ]


# --- Transcript backend ---


def select_transcript_track(all_tracks: list, english_only: bool = True) -> tuple[object | None, str]:
    """Structurally distinguish native English audio from YouTube AI auto-dubs.

    YouTube's ASR emits exact 2-letter `en` for English-spoken videos (even when
    auto-dubbed outward into 18 other languages), whereas non-English videos auto-dubbed
    into English carry regional `en-US`/`en-GB` (`is_generated=True`) alongside a native
    2-letter non-English ASR track (`hi`, `es`, `ta`, ...) and NO exact `en` track.
    """
    if not all_tracks:
        raise StopIteration("No transcript tracks")

    manual_en = [t for t in all_tracks if not t.is_generated and t.language_code.lower().startswith("en")]
    native_en_asr = [t for t in all_tracks if t.is_generated and t.language_code.lower() == "en"]
    regional_en_asr = [
        t for t in all_tracks
        if t.is_generated and t.language_code.lower().startswith("en-")
    ]
    other_asr = [
        t for t in all_tracks
        if t.is_generated and not t.language_code.lower().startswith("en")
    ]

    # Case 1: Native 2-letter `en` ASR present -> genuine English audio.
    # Prefer manual English track for cleaner punctuation if creator uploaded one too.
    if native_en_asr:
        chosen = manual_en[0] if manual_en else native_en_asr[0]
        return chosen, "en"

    # Case 2: Manual English track with NO competing non-English ASR track -> genuine English.
    if manual_en and not other_asr:
        return manual_en[0], "en"

    # Case 3: Only regional auto-generated `en-*` (e.g. `en-US`) alongside non-English ASR
    # (e.g. `hi`) -> YouTube AI auto-dub over non-English original audio!
    if regional_en_asr and other_asr:
        native_code = other_asr[0].language_code
        if english_only:
            return None, f"non_en:dubbed_from_{native_code}"
        return regional_en_asr[0], f"dub:{regional_en_asr[0].language_code}"

    # Case 4: Manual English over non-English ASR (translated subs on non-English audio)
    if manual_en and other_asr:
        native_code = other_asr[0].language_code
        if english_only:
            return None, f"non_en:subtitled_from_{native_code}"
        return manual_en[0], f"sub:{manual_en[0].language_code}"

    # Case 5: Regional `en-*` with NO other language tracks at all -> English audio.
    if regional_en_asr:
        return regional_en_asr[0], "en"

    # Case 6: Purely non-English video.
    first = all_tracks[0]
    lang = getattr(first, "language_code", None) or "unknown"
    if english_only:
        return None, f"non_en:{lang}"
    return first, lang


def fetch_transcript_api(
    video_id: str,
    english_only: bool = True,
    timeout: float = 5.0,
    log_path: str | Path | None = None,
) -> tuple[list[dict], str]:
    """Fetch transcript in a single `.list()` call using a per-fetch deadline-bound session.

    Uses structural track analysis (`select_transcript_track`) plus Zipfian English
    function-word verification to reject YouTube AI auto-dubs and mis-tagged ASR tracks
    without maintaining word blocklists.
    """
    from .rank import is_spoken_english_text

    prev_vid = getattr(_THREAD_LOCAL, "current_video_id", None)
    prev_log = getattr(_THREAD_LOCAL, "current_log_path", None)
    cancel_ev = getattr(_THREAD_LOCAL, "cancel_event", None)
    deadline = getattr(_THREAD_LOCAL, "fetch_deadline", None)
    session_ref = getattr(_THREAD_LOCAL, "session_ref", None)
    eff_deadline = deadline if deadline is not None else (time.monotonic() + max(0.5, float(timeout)))

    _THREAD_LOCAL.current_video_id = video_id
    if log_path is not None:
        _THREAD_LOCAL.current_log_path = log_path
    ytt_api, session = _get_ytt_api(timeout=timeout, deadline=eff_deadline, cancel_event=cancel_ev)
    if session_ref is not None:
        session_ref["session"] = session
    try:
        all_tracks = list(ytt_api.list(video_id))
        track, resolved_lang = select_transcript_track(all_tracks, english_only=english_only)
        if track is None:
            return [], resolved_lang

        snippets = track.fetch().to_raw_data()
        if english_only and resolved_lang == "en" and not is_spoken_english_text(snippets):
            # Catches non-English audio where YouTube ASR was mis-set to `en` (garbled phonetics)
            return [], "non_en:asr_mismatch"
        return snippets, resolved_lang
    finally:
        if session_ref is not None:
            session_ref.pop("session", None)
        try:
            session.close()
        except Exception:
            pass
        _THREAD_LOCAL.current_video_id = prev_vid
        _THREAD_LOCAL.current_log_path = prev_log


async def fetch_one(
    video: dict,
    sem: asyncio.Semaphore,
    fetch_timeout: float = 6.0,
    db_path: str = DB_PATH,
    quiet: bool = False,
    skip_live_youtube: bool = False,
    english_only: bool = True,
    fetch_gap_min: float = DEFAULT_FETCH_GAP_MIN,
    fetch_gap_max: float = DEFAULT_FETCH_GAP_MAX,
    pacing_file: Path = _PACING_FILE,
    live_lock_file: Path = _LIVE_LOCK_FILE,
    cooldown_file: Path = _COOLDOWN_FILE,
    non_en_ttl_sec: float = DEFAULT_NON_EN_SKIP_TTL_SEC,
    log_path: str | Path | None = None,
) -> dict:
    vid_id = video["id"]

    # 1. Cache check on the main loop (safe, instant, no SQLite lock contention)
    cached = get_cached_transcript(vid_id, db_path=db_path)
    if cached is not None:
        transcript, lang = cached
        video["transcript"] = transcript
        video["lang"] = lang
        video["fetch_status"] = "cached"
        update_video_metadata(video, db_path=db_path)
        if transcript and not has_indexed_chunks(vid_id, db_path=db_path):
            index_transcript_chunks(vid_id, transcript, lang=lang, db_path=db_path)
        log_event(
            step="cache_hit",
            status="cached",
            video_id=vid_id,
            detail=f"lang={lang} snippets={len(transcript)}",
            log_path=log_path,
        )
        return video

    # 1b. Expiring non-English skip cache (bypassed completely when `--all-langs` sets english_only=False)
    if english_only:
        cached_skip_lang = get_cached_non_english_skip(vid_id, db_path=db_path)
        if cached_skip_lang is not None:
            video["transcript"] = []
            video["lang"] = cached_skip_lang
            video["fetch_status"] = "cached:non_en_skip"
            log_event(
                step="non_en_skip_cache",
                status="skipped",
                video_id=vid_id,
                detail=f"lang={cached_skip_lang}",
                log_path=log_path,
            )
            return video

    # 2. If in shared cooldown after a recent IpBlocked/RequestBlocked, stop ALL live fetching immediately
    if skip_live_youtube or is_in_cooldown(cooldown_file=cooldown_file):
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = "transient:Cooldown"
        log_event(
            step="cooldown_skip",
            status="transient:Cooldown",
            video_id=vid_id,
            log_path=log_path,
        )
        return video

    # 3. Live caption fetch: strictly ONE at a time (in-process semaphore + cross-process lock)
    #    with an uncapped configurable gap between consecutive live fetches.
    #    Invariants:
    #    - Never hold `.live_fetch.lock` while sleeping out the pacing gap (so interactive
    #      searches are never blocked behind a background worker's long 15-30s gap).
    #    - The worker thread MUST finish completely BEFORE `lock_fh` is released so no
    #      background request ever continues after lock release (even on timeout or cancel).
    vid_start = time.perf_counter()
    fetch_started_at = time.time()
    lock_fh = None
    saved_on_cancel = False
    try:
        async with sem:
            lo_gap = max(0.0, float(fetch_gap_min))
            hi_gap = max(lo_gap, float(fetch_gap_max))
            last_seen_ts: float | None = None
            chosen_gap = 0.0

            while True:
                if is_in_cooldown(cooldown_file=cooldown_file):
                    video["transcript"] = []
                    video["lang"] = "none"
                    video["fetch_status"] = "transient:Cooldown"
                    log_event(
                        step="cooldown_skip",
                        status="transient:Cooldown",
                        video_id=vid_id,
                        log_path=log_path,
                    )
                    return video

                # Sleep out any pacing gap BEFORE acquiring the cross-process lock
                cur_last_ts = read_last_fetch_timestamp(pacing_file)
                if cur_last_ts > 0.0 and cur_last_ts != last_seen_ts:
                    last_seen_ts = cur_last_ts
                    chosen_gap = random.uniform(lo_gap, hi_gap) if hi_gap > lo_gap else lo_gap
                    wait_sec = max(0.0, (cur_last_ts + chosen_gap) - time.time())
                    if wait_sec > 0:
                        log_event(
                            step="pacing_wait",
                            status="waiting",
                            video_id=vid_id,
                            detail=f"wait_sec={wait_sec:.2f}",
                            log_path=log_path,
                        )
                        await asyncio.sleep(wait_sec)
                        if is_in_cooldown(cooldown_file=cooldown_file):
                            video["transcript"] = []
                            video["lang"] = "none"
                            video["fetch_status"] = "transient:Cooldown"
                            log_event(
                                step="cooldown_skip",
                                status="transient:Cooldown",
                                video_id=vid_id,
                                log_path=log_path,
                            )
                            return video

                # Acquire the cross-process lock only when ready to issue the live fetch
                lock_fh = await _acquire_cross_process_live_lock_async(live_lock_file)
                live_attempted = False
                try:
                    if is_in_cooldown(cooldown_file=cooldown_file):
                        video["transcript"] = []
                        video["lang"] = "none"
                        video["fetch_status"] = "transient:Cooldown"
                        log_event(
                            step="cooldown_skip",
                            status="transient:Cooldown",
                            video_id=vid_id,
                            log_path=log_path,
                        )
                        return video

                    # If another process completed a live fetch while we were waiting, release
                    # the lock immediately and sleep out the new gap outside the lock.
                    fresh_last_ts = read_last_fetch_timestamp(pacing_file)
                    if fresh_last_ts > 0.0 and (last_seen_ts is None or fresh_last_ts > last_seen_ts):
                        last_seen_ts = fresh_last_ts
                        chosen_gap = random.uniform(lo_gap, hi_gap) if hi_gap > lo_gap else lo_gap
                        recheck_wait = max(0.0, (fresh_last_ts + chosen_gap) - time.time())
                        if recheck_wait > 0:
                            _release_cross_process_live_lock(lock_fh)
                            lock_fh = None
                            log_event(
                                step="pacing_wait",
                                status="waiting",
                                video_id=vid_id,
                                detail=f"wait_sec={recheck_wait:.2f}",
                                log_path=log_path,
                            )
                            await asyncio.sleep(recheck_wait)
                            continue

                    vid_start = time.perf_counter()
                    fetch_started_at = time.time()
                    live_attempted = True
                    cancel_event = threading.Event()
                    session_ref: dict = {}
                    deadline = time.monotonic() + fetch_timeout

                    def _run_fetch_in_worker() -> tuple[list[dict], str]:
                        prev_vid = getattr(_THREAD_LOCAL, "current_video_id", None)
                        prev_log = getattr(_THREAD_LOCAL, "current_log_path", None)
                        prev_ev = getattr(_THREAD_LOCAL, "cancel_event", None)
                        prev_dl = getattr(_THREAD_LOCAL, "fetch_deadline", None)
                        prev_sr = getattr(_THREAD_LOCAL, "session_ref", None)
                        _THREAD_LOCAL.current_video_id = vid_id
                        _THREAD_LOCAL.current_log_path = log_path
                        _THREAD_LOCAL.cancel_event = cancel_event
                        _THREAD_LOCAL.fetch_deadline = deadline
                        _THREAD_LOCAL.session_ref = session_ref
                        try:
                            return fetch_transcript_api(vid_id, english_only, max(0.5, fetch_timeout))
                        finally:
                            _THREAD_LOCAL.current_video_id = prev_vid
                            _THREAD_LOCAL.current_log_path = prev_log
                            _THREAD_LOCAL.cancel_event = prev_ev
                            _THREAD_LOCAL.fetch_deadline = prev_dl
                            _THREAD_LOCAL.session_ref = prev_sr

                    loop = asyncio.get_running_loop()
                    worker = loop.run_in_executor(None, _run_fetch_in_worker)
                    try:
                        done, _ = await asyncio.wait({worker}, timeout=fetch_timeout)
                        if worker not in done:
                            cancel_event.set()
                            _abort_session(session_ref)
                            # Strictly wait for worker thread exit BEFORE releasing the lock
                            while not worker.done():
                                try:
                                    await asyncio.shield(worker)
                                except BaseException:
                                    if worker.done():
                                        break
                            raise TimeoutError(f"Transcript fetch exceeded {fetch_timeout:.1f}s")
                        transcript, lang = worker.result()
                    except asyncio.CancelledError:
                        cancel_event.set()
                        _abort_session(session_ref)
                        # Strictly wait for worker thread exit BEFORE releasing the lock
                        while not worker.done():
                            try:
                                await asyncio.shield(worker)
                            except BaseException:
                                if worker.done():
                                    break
                        # If the fetch already returned a valid transcript right as cancel arrived, save it!
                        if worker.done() and not worker.cancelled() and worker.exception() is None:
                            try:
                                done_tr, done_lang = worker.result()
                                if done_lang.startswith("non_en:"):
                                    native_l = done_lang.split(":", 1)[1]
                                    save_non_english_skip(vid_id, native_l, ttl_sec=non_en_ttl_sec, db_path=db_path)
                                    video["transcript"] = []
                                    video["lang"] = native_l
                                    video["fetch_status"] = "skipped:non_en_track"
                                else:
                                    save_cached_transcript(video, done_tr, lang=done_lang, db_path=db_path)
                                    index_transcript_chunks(vid_id, done_tr, lang=done_lang, db_path=db_path)
                                    video["transcript"] = done_tr
                                    video["lang"] = done_lang
                                    video["fetch_status"] = "fetched"
                                saved_on_cancel = True
                            except Exception:
                                pass
                        raise
                    except Exception as exc:
                        if type(exc).__name__ in ("IpBlocked", "RequestBlocked"):
                            # Set cooldown atomically WHILE STILL HOLDING `lock_fh` so neither
                            # queued tasks nor sibling processes can fire another live request.
                            cd_sec = set_cooldown(cooldown_file=cooldown_file)
                            video["cooldown_sec"] = cd_sec
                            log_event(
                                step="cooldown_set",
                                status=f"transient:{type(exc).__name__}",
                                video_id=vid_id,
                                error=f"Cooldown set for {int(cd_sec)}s after first block",
                                log_path=log_path,
                            )
                        raise
                    break
                finally:
                    if live_attempted:
                        # Record live YouTube hit time even on error/timeout so the next request honors the full gap
                        record_live_fetch_timestamp(pacing_file=pacing_file)
                    if lock_fh is not None:
                        _release_cross_process_live_lock(lock_fh)
                        lock_fh = None

        clear_cooldown(started_at=fetch_started_at, cooldown_file=cooldown_file)
        if lang.startswith("non_en:"):
            native_lang = lang.split(":", 1)[1]
            video["transcript"] = []
            video["lang"] = native_lang
            video["fetch_status"] = "skipped:non_en_track"
            save_non_english_skip(
                vid_id, native_lang, ttl_sec=non_en_ttl_sec, db_path=db_path
            )
            elapsed_ms = (time.perf_counter() - vid_start) * 1000.0
            log_event(
                step="fetch_transcript",
                status="skipped:non_en_track",
                video_id=vid_id,
                elapsed_ms=elapsed_ms,
                detail=f"lang={native_lang}",
                log_path=log_path,
            )
            log(
                f"  [{vid_id}] non-English track ({native_lang}, skipped & cached skip) in {elapsed_ms / 1000.0:.2f}s",
                quiet=quiet,
            )
            return video

        video["transcript"] = transcript
        video["lang"] = lang
        video["fetch_status"] = "fetched"
        save_cached_transcript(video, transcript, lang=lang, db_path=db_path)
        index_transcript_chunks(vid_id, transcript, lang=lang, db_path=db_path)
        elapsed_ms = (time.perf_counter() - vid_start) * 1000.0
        log_event(
            step="fetch_transcript",
            status="fetched",
            video_id=vid_id,
            elapsed_ms=elapsed_ms,
            detail=f"lang={lang} snippets={len(transcript)}",
            log_path=log_path,
        )
        log(
            f"  [{vid_id}] ({lang}) {len(transcript)} snippets in {elapsed_ms / 1000.0:.2f}s",
            quiet=quiet,
        )
    except PERMANENT_TRANSCRIPT_ERRORS as exc:
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = "no_captions"
        save_cached_transcript(video, [], lang="none", db_path=db_path)
        elapsed_ms = (time.perf_counter() - vid_start) * 1000.0
        log_event(
            step="fetch_transcript",
            status="no_captions",
            video_id=vid_id,
            error=exc,
            elapsed_ms=elapsed_ms,
            log_path=log_path,
        )
        log(
            f"  [{vid_id}] no captions ({type(exc).__name__}, cached) in {elapsed_ms / 1000.0:.2f}s",
            quiet=quiet,
        )
    except asyncio.CancelledError as exc:
        if not saved_on_cancel:
            video["transcript"] = []
            video["lang"] = "none"
            video["fetch_status"] = "cancelled_early"
        log_event(
            step="fetch_transcript",
            status=video["fetch_status"],
            video_id=vid_id,
            error=exc,
            elapsed_ms=(time.perf_counter() - vid_start) * 1000.0,
            log_path=log_path,
        )
        raise
    except Exception as exc:
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = f"transient:{type(exc).__name__}"
        elapsed_ms = (time.perf_counter() - vid_start) * 1000.0
        log_event(
            step="fetch_transcript",
            status=video["fetch_status"],
            video_id=vid_id,
            error=exc,
            elapsed_ms=elapsed_ms,
            log_path=log_path,
        )
        log(
            f"  [{vid_id}] transient failure ({type(exc).__name__}) in {elapsed_ms / 1000.0:.2f}s",
            quiet=quiet,
        )
    return video


async def fetch_candidates(
    query: str,
    max_results: int = 12,
    max_concurrency: int = 1,
    fetch_timeout: float = 6.0,
    fetch_gap_min: float = DEFAULT_FETCH_GAP_MIN,
    fetch_gap_max: float = DEFAULT_FETCH_GAP_MAX,
    db_path: str = DB_PATH,
    quiet: bool = False,
    log_path: str | Path | None = None,
    cooldown_file: Path = _COOLDOWN_FILE,
) -> list[dict]:
    """Search candidate videos and populate/index their transcripts one live fetch at a time."""
    init_db(db_path)
    in_cd = is_in_cooldown(cooldown_file=cooldown_file)
    inv_up = check_invidious_is_up()
    videos: list[dict] = []
    if inv_up:
        try:
            videos = search_with_invidious(query, max_results=max_results)
            log_event(step="invidious_search", status="ok", detail=f"candidates={len(videos)}", log_path=log_path)
        except Exception as exc:
            log_event(step="invidious_search", status="error", error=exc, log_path=log_path)
            if in_cd:
                log_event(
                    step="ytdlp_search",
                    status="skipped_cooldown",
                    error="Active cooldown; skipped fallback yt-dlp search",
                    log_path=log_path,
                )
            else:
                videos = search_with_ytdlp(query, max_results=max_results)
                log_event(step="ytdlp_search", status="ok", detail=f"candidates={len(videos)}", log_path=log_path)
    elif in_cd:
        log_event(
            step="ytdlp_search",
            status="skipped_cooldown",
            error="Active cooldown; skipped fallback yt-dlp search",
            log_path=log_path,
        )
    else:
        videos = search_with_ytdlp(query, max_results=max_results)
        log_event(step="ytdlp_search", status="ok", detail=f"candidates={len(videos)}", log_path=log_path)

    sem = asyncio.Semaphore(1)  # Strictly one live fetch at a time
    await asyncio.gather(
        *(
            fetch_one(
                v,
                sem,
                fetch_timeout=fetch_timeout,
                db_path=db_path,
                quiet=quiet,
                skip_live_youtube=in_cd,
                fetch_gap_min=fetch_gap_min,
                fetch_gap_max=fetch_gap_max,
                cooldown_file=cooldown_file,
                log_path=log_path,
            )
            for v in videos
        )
    )
    return videos
