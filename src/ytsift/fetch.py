"""Search and transcript-fetching layer for `ytsift`.

Zero-setup throttling defenses (no proxies, cookies, or paid APIs required):
1. Cross-process polite pacing (`~/.cache/ytsift/.last_fetch_ts`) spaces live caption
   requests slightly even when multiple `ytsift` processes run concurrently.
2. Shared cooldown marker (`~/.cache/ytsift/.block_until`): once YouTube trips
   `IpBlocked` / `RequestBlocked`, subsequent calls within 120s skip live YouTube
   caption hits so they don't extend the IP ban.
3. Optional local Invidious captions fallback (`/api/v1/captions/<id>`) when
   `youtube-transcript-api` is throttled and a local Invidious instance is running.
4. Permanent misses (`TranscriptsDisabled`, `NoTranscriptFound`, etc.) are cached as
   `[]` / `lang="none"`; transient network/IP blocks are NEVER cached in SQLite.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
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
    get_cached_transcript,
    has_indexed_chunks,
    index_transcript_chunks,
    init_db,
    save_cached_transcript,
    update_video_metadata,
)

try:
    import fcntl
except ImportError:  # Windows fallback
    fcntl = None  # type: ignore

INVIDIOUS_BASE = os.environ.get("YTSIFT_INVIDIOUS_URL", "http://127.0.0.1:3000")
_STATE_DIR = Path.home() / ".cache" / "ytsift"
_PACING_FILE = _STATE_DIR / ".last_fetch_ts"
_COOLDOWN_FILE = _STATE_DIR / ".block_until"
_MIN_LIVE_SPACING_SEC = 0.60
_COOLDOWN_STEPS_SEC = (30.0, 60.0, 120.0)
_THREAD_LOCAL = threading.local()

PERMANENT_TRANSCRIPT_ERRORS = (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    VideoUnplayable,
    StopIteration,
)

_VTT_TIME_RE = re.compile(
    r"^(?:(\d{2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, file=sys.stderr)


# --- Cross-process pacing & cooldown helpers (zero user setup) ---

def _pace_live_fetch() -> float:
    """Reserve the next polite fetch slot across all running `ytsift` processes."""
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    wait_sec = 0.0
    try:
        with open(_PACING_FILE, "a+", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.seek(0)
            raw = f.read().strip()
            last_ts = float(raw) if raw else 0.0
            next_slot = max(now, last_ts + _MIN_LIVE_SPACING_SEC + random.uniform(0.15, 0.35))
            wait_sec = max(0.0, next_slot - now)
            f.seek(0)
            f.truncate()
            f.write(f"{next_slot:.4f}")
            f.flush()
    except OSError:
        return random.uniform(0.15, 0.35)
    return min(wait_sec, 3.0)


def _read_cooldown_state() -> tuple[float, int]:
    try:
        raw = _COOLDOWN_FILE.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            data = json.loads(raw)
            return float(data.get("until", 0.0)), int(data.get("level", 0))
        return float(raw), 1
    except (OSError, ValueError, TypeError):
        return 0.0, 0


def is_in_cooldown() -> bool:
    """Return True if a recent `IpBlocked` set a shared adaptive cooldown window."""
    until_ts, _ = _read_cooldown_state()
    return time.time() < until_ts


def set_cooldown(seconds: float | None = None) -> float:
    """Record an adaptive cooldown (30s -> 60s -> 120s) so back-to-back calls don't extend an IP ban."""
    _, prev_level = _read_cooldown_state()
    next_level = min(len(_COOLDOWN_STEPS_SEC) - 1, prev_level)
    duration = seconds if seconds is not None else _COOLDOWN_STEPS_SEC[next_level]
    try:
        _STATE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {"until": round(time.time() + duration, 2), "level": min(len(_COOLDOWN_STEPS_SEC) - 1, prev_level + 1)}
        _COOLDOWN_FILE.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass
    return duration


def clear_cooldown() -> None:
    """Reset adaptive cooldown once a live YouTube caption fetch succeeds."""
    try:
        if _COOLDOWN_FILE.exists():
            _COOLDOWN_FILE.unlink()
    except OSError:
        pass


class _TimeoutSession(requests.Session):
    """`requests.Session` enforcing a hard connect/read timeout on every call so hung
    YouTube sockets never outlive `asyncio.wait_for` and block process exit."""

    def __init__(self, timeout: float = 5.0) -> None:
        super().__init__()
        self._default_timeout = timeout

    def request(self, method: str, url: str, **kwargs):
        kwargs.setdefault("timeout", (3.0, self._default_timeout))
        return super().request(method, url, **kwargs)


def _get_ytt_api(timeout: float = 5.0) -> YouTubeTranscriptApi:
    """Reuse a thread-local `_TimeoutSession` (HTTP keep-alive + cookies + hard timeout)."""
    api = getattr(_THREAD_LOCAL, "ytt_api", None)
    if api is None:
        session = _TimeoutSession(timeout=timeout)
        session.headers.update({"Accept-Language": "en-US,en;q=0.9"})
        api = YouTubeTranscriptApi(http_client=session)
        _THREAD_LOCAL.ytt_api = api
    return api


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


# --- Transcript backends ---

def _parse_webvtt(vtt_text: str) -> list[dict]:
    """Minimal WebVTT parser returning `[{text, start, duration}, ...]`."""
    snippets: list[dict] = []
    lines = vtt_text.splitlines()
    i = 0
    while i < len(lines):
        m = _VTT_TIME_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        start = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        end = int(m.group(5) or 0) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        i += 1
        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            cue_lines.append(_TAG_RE.sub("", lines[i]).strip())
            i += 1
        text = " ".join(x for x in cue_lines if x).strip()
        if text and (not snippets or snippets[-1]["text"] != text):
            snippets.append({"text": text, "start": start, "duration": max(0.0, end - start)})
    return snippets


def fetch_transcript_invidious(video_id: str, base_url: str = INVIDIOUS_BASE) -> tuple[list[dict], str] | None:
    """Best-effort local Invidious `/api/v1/captions/<id>` fallback."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/v1/captions/{video_id}", timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        captions = data.get("captions") or []
        if not captions:
            return None
        chosen = next(
            (c for c in captions if str(c.get("language_code", "")).startswith("en")),
            captions[0],
        )
        rel_url = chosen.get("url")
        if not rel_url:
            return None
        cap_url = rel_url if rel_url.startswith("http") else f"{base_url}{rel_url}"
        with urllib.request.urlopen(cap_url, timeout=5) as resp:
            vtt = resp.read().decode("utf-8", errors="replace")
        snippets = _parse_webvtt(vtt)
        if not snippets:
            return None
        return snippets, (chosen.get("language_code") or "en")
    except Exception:
        return None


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
) -> tuple[list[dict], str]:
    """Fetch transcript in a single `.list()` call using a reused HTTP session.

    Uses structural track analysis (`select_transcript_track`) plus Zipfian English
    function-word verification to reject YouTube AI auto-dubs and mis-tagged ASR tracks
    without maintaining word blocklists.
    """
    from .rank import is_spoken_english_text

    ytt_api = _get_ytt_api(timeout=timeout)
    all_tracks = list(ytt_api.list(video_id))
    track, resolved_lang = select_transcript_track(all_tracks, english_only=english_only)
    if track is None:
        return [], resolved_lang

    snippets = track.fetch().to_raw_data()
    if english_only and resolved_lang == "en" and not is_spoken_english_text(snippets):
        # Catches non-English audio where YouTube ASR was mis-set to `en` (garbled phonetics)
        return [], "non_en:asr_mismatch"
    return snippets, resolved_lang


async def fetch_one(
    video: dict,
    sem: asyncio.Semaphore,
    fetch_timeout: float = 6.0,
    db_path: str = DB_PATH,
    quiet: bool = False,
    invidious_up: bool = False,
    skip_live_youtube: bool = False,
    english_only: bool = True,
    invidious_cap_state: dict | None = None,
) -> dict:
    # 1. Cache check on the main loop (safe, instant, no SQLite lock contention)
    cached = get_cached_transcript(video["id"], db_path=db_path)
    if cached is not None:
        transcript, lang = cached
        video["transcript"] = transcript
        video["lang"] = lang
        video["fetch_status"] = "cached"
        update_video_metadata(video, db_path=db_path)
        if transcript and not has_indexed_chunks(video["id"], db_path=db_path):
            index_transcript_chunks(video["id"], transcript, lang=lang, db_path=db_path)
        return video

    def _can_try_invidious_caps() -> bool:
        if not invidious_up:
            return False
        if invidious_cap_state is not None and invidious_cap_state.get("broken"):
            return False
        return True

    async def _try_invidious_caps() -> tuple[list[dict], str] | None:
        res = await asyncio.to_thread(fetch_transcript_invidious, video["id"])
        if res is None and invidious_cap_state is not None:
            # Stop hammering local Invidious /api/v1/captions if it returns HTTP 500/empty
            invidious_cap_state["broken"] = True
        return res

    # 2. If in shared cooldown after a recent IpBlocked, skip direct YouTube requests
    if skip_live_youtube:
        if _can_try_invidious_caps():
            inv_cap = await _try_invidious_caps()
            if inv_cap is not None:
                transcript, lang = inv_cap
                video["transcript"] = transcript
                video["lang"] = lang
                video["fetch_status"] = "fetched:invidious"
                save_cached_transcript(video, transcript, lang=lang, db_path=db_path)
                index_transcript_chunks(video["id"], transcript, lang=lang, db_path=db_path)
                return video
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = "transient:Cooldown"
        return video

    # 3. Live caption fetch under semaphore + cross-process polite pacing
    vid_start = time.perf_counter()
    try:
        async with sem:
            wait_sec = _pace_live_fetch()
            if wait_sec > 0:
                await asyncio.sleep(wait_sec)
            vid_start = time.perf_counter()
            transcript, lang = await asyncio.wait_for(
                asyncio.to_thread(fetch_transcript_api, video["id"], english_only, max(2.0, fetch_timeout - 0.5)),
                timeout=fetch_timeout,
            )
        clear_cooldown()
        if lang.startswith("non_en:"):
            native_lang = lang.split(":", 1)[1]
            video["transcript"] = []
            video["lang"] = native_lang
            video["fetch_status"] = "skipped:non_en_track"
            log(
                f"  [{video['id']}] non-English track ({native_lang}, skipped download) in {time.perf_counter() - vid_start:.2f}s",
                quiet=quiet,
            )
            return video

        video["transcript"] = transcript
        video["lang"] = lang
        video["fetch_status"] = "fetched"
        save_cached_transcript(video, transcript, lang=lang, db_path=db_path)
        index_transcript_chunks(video["id"], transcript, lang=lang, db_path=db_path)
        log(
            f"  [{video['id']}] ({lang}) {len(transcript)} snippets in {time.perf_counter() - vid_start:.2f}s",
            quiet=quiet,
        )
    except PERMANENT_TRANSCRIPT_ERRORS as exc:
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = "no_captions"
        save_cached_transcript(video, [], lang="none", db_path=db_path)
        log(
            f"  [{video['id']}] no captions ({type(exc).__name__}, cached) in {time.perf_counter() - vid_start:.2f}s",
            quiet=quiet,
        )
    except asyncio.CancelledError:
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = "cancelled_early"
        raise
    except Exception as exc:
        # Before giving up on a throttled video, try local Invidious captions once if healthy
        if _can_try_invidious_caps() and type(exc).__name__ in ("IpBlocked", "RequestBlocked"):
            inv_cap = await _try_invidious_caps()
            if inv_cap is not None:
                transcript, lang = inv_cap
                video["transcript"] = transcript
                video["lang"] = lang
                video["fetch_status"] = "fetched:invidious"
                save_cached_transcript(video, transcript, lang=lang, db_path=db_path)
                index_transcript_chunks(video["id"], transcript, lang=lang, db_path=db_path)
                log(
                    f"  [{video['id']}] ({lang}) via Invidious captions ({len(transcript)} snippets)",
                    quiet=quiet,
                )
                return video

        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = f"transient:{type(exc).__name__}"
        log(
            f"  [{video['id']}] transient failure ({type(exc).__name__}) in {time.perf_counter() - vid_start:.2f}s",
            quiet=quiet,
        )
    return video


async def fetch_candidates(
    query: str,
    max_results: int = 12,
    max_concurrency: int = 2,
    fetch_timeout: float = 6.0,
    db_path: str = DB_PATH,
    quiet: bool = False,
) -> list[dict]:
    """Search candidate videos and populate/index their transcripts concurrently."""
    init_db(db_path)
    inv_up = check_invidious_is_up()
    if inv_up:
        try:
            videos = search_with_invidious(query, max_results=max_results)
        except Exception:
            videos = search_with_ytdlp(query, max_results=max_results)
    else:
        videos = search_with_ytdlp(query, max_results=max_results)

    in_cd = is_in_cooldown()
    sem = asyncio.Semaphore(max_concurrency)
    await asyncio.gather(
        *(
            fetch_one(
                v,
                sem,
                fetch_timeout=fetch_timeout,
                db_path=db_path,
                quiet=quiet,
                invidious_up=inv_up,
                skip_live_youtube=in_cd,
            )
            for v in videos
        )
    )
    return videos
