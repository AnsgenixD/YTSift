"""Unified production engine for `ytsift`.

Combines the winning pipeline components validated in benchmarks:
- Search: Local Invidious `/api/v1/search` (~0.5s) -> `yt-dlp ytsearchN:` fallback (~1.2s).
- Fetch (Pipeline F): Concurrent `asyncio.as_completed` + `Semaphore` + per-video timeout
  (cuts off 11-21s YouTube stalls) + optional early exit once N confident hits land.
- Cache: Shared SQLite + FTS5 (`porter unicode61`) full-transcript overlapping chunk index
  at `~/.cache/yt_transcript_tool/transcripts.db`, caching permanent caption misses while
  leaving transient network/IP blocks uncached.
- Default Ranker (`Code.py` / Pipeline B / Pipeline E): Traction-weighted BM25 + views/day +
  recency (or `--rrf` Reciprocal Rank Fusion), with optional `--moments` distinct timestamps.
- Resilience Fallback (Pipeline A): Automatically ranks transiently blocked (`IpBlocked` /
  timeout / SSL) videos via Title + Description + Channel BM25 so campus Wi-Fi or rate-limit
  bursts never return empty results.
- Optional Neural Upgrade (Pipeline D `--rerank`): Stage-2 Cross-Encoder funnel on Apple
  Silicon Metal (`mps`) using local cached weights (`local_files_only=True` first).
"""
from __future__ import annotations

import asyncio
from contextlib import closing
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeTranscriptApi,
)
import yt_dlp

INVIDIOUS_BASE = os.environ.get("YTSIFT_INVIDIOUS_URL", "http://127.0.0.1:3000")
DB_PATH = os.environ.get(
    "YTSIFT_DB_PATH",
    str(Path.home() / ".cache" / "ytsift" / "transcripts.db"),
)
ML_PYTHON = Path(os.environ.get("YTSIFT_ML_PYTHON", str(Path.home() / "miniforge3" / "bin" / "python")))

PERMANENT_TRANSCRIPT_ERRORS = (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    VideoUnplayable,
    StopIteration,
)

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "be", "it", "this", "that", "what", "whats", "how", "why", "do", "does",
    "i", "me", "my", "you", "s", "about", "video", "videos", "explain", "explained",
}


def _log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, file=sys.stderr)


def init_db(db_path: str = DB_PATH) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transcripts (
                video_id TEXT PRIMARY KEY,
                title TEXT,
                views INTEGER,
                timestamp INTEGER,
                lang TEXT,
                transcript_json TEXT
            )
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(transcripts)")}
        if "lang" not in cols:
            conn.execute("ALTER TABLE transcripts ADD COLUMN lang TEXT")

        chunk_cols = {row[1] for row in conn.execute("PRAGMA table_info(transcript_chunks)")}
        if chunk_cols and "lang" not in chunk_cols:
            conn.execute("DROP TABLE transcript_chunks")

        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS transcript_chunks USING fts5(
                transcript,
                video_id UNINDEXED,
                lang UNINDEXED,
                start_sec UNINDEXED,
                end_sec UNINDEXED,
                tokenize = 'porter unicode61'
            )
            """
        )


def get_cached_transcript(video_id: str, db_path: str = DB_PATH) -> tuple[list[dict], str] | None:
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT transcript_json, lang FROM transcripts WHERE video_id = ?",
            (video_id,),
        ).fetchone()
    if row is not None:
        return json.loads(row[0]), (row[1] or "unknown")
    return None


def save_cached_transcript(
    video: dict,
    transcript: list[dict],
    lang: str = "unknown",
    db_path: str = DB_PATH,
) -> None:
    params = (
        video["id"],
        video.get("title"),
        video.get("views"),
        video.get("upload_date"),
        lang,
        json.dumps(transcript),
    )
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO transcripts (video_id, title, views, timestamp, lang, transcript_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            params,
        )


def update_video_metadata(video: dict, db_path: str = DB_PATH) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE transcripts SET title = ?, views = ?, timestamp = COALESCE(?, timestamp) "
            "WHERE video_id = ?",
            (video.get("title"), video.get("views"), video.get("upload_date"), video["id"]),
        )


def has_indexed_chunks(video_id: str, db_path: str = DB_PATH) -> bool:
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT 1 FROM transcript_chunks WHERE video_id = ? LIMIT 1",
            (video_id,),
        ).fetchone()
    return row is not None


def index_transcript_chunks(
    video_id: str,
    transcript: list[dict],
    lang: str = "unknown",
    db_path: str = DB_PATH,
    chunk_snippets: int = 12,
    chunk_stride: int | None = None,
) -> None:
    if chunk_snippets <= 0:
        raise ValueError("chunk_snippets must be positive")
    stride = chunk_stride if chunk_stride else max(1, chunk_snippets // 2)

    valid = [
        s for s in (transcript or [])
        if isinstance(s, dict) and isinstance(s.get("start"), (int, float))
    ]

    chunks = []
    for i in range(0, len(valid), stride):
        group = valid[i : i + chunk_snippets]
        text = " ".join((s.get("text") or "").strip() for s in group).strip()
        if text:
            start_sec = group[0]["start"]
            last = group[-1]
            end_sec = last["start"] + (last.get("duration") or 0)
            chunks.append((text, video_id, lang, start_sec, end_sec))
        if i + chunk_snippets >= len(valid):
            break

    if not chunks:
        return

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM transcript_chunks WHERE video_id = ?", (video_id,))
        conn.executemany(
            """
            INSERT INTO transcript_chunks (transcript, video_id, lang, start_sec, end_sec)
            VALUES (?, ?, ?, ?, ?)
            """,
            chunks,
        )


def get_context_window(
    video_id: str,
    center_sec: float,
    window_sec: float | None = 180.0,
    db_path: str = DB_PATH,
) -> list[dict]:
    cached = get_cached_transcript(video_id, db_path)
    if cached is None:
        return []
    transcript, _ = cached
    valid = [
        s for s in transcript
        if isinstance(s, dict) and isinstance(s.get("start"), (int, float))
    ]
    if window_sec is None:
        return valid
    lo, hi = center_sec - window_sec / 2.0, center_sec + window_sec / 2.0
    return [s for s in valid if lo <= s["start"] <= hi]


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


def fetch_transcript_api(video_id: str) -> tuple[list[dict], str]:
    ytt_api = YouTubeTranscriptApi()
    try:
        transcript = ytt_api.fetch(video_id, languages=["en"])
        return transcript.to_raw_data(), (getattr(transcript, "language_code", None) or "en")
    except NoTranscriptFound:
        transcript_list = ytt_api.list(video_id)
        first_available = next(iter(transcript_list))
        lang = getattr(first_available, "language_code", None) or "unknown"
        return first_available.fetch().to_raw_data(), lang


async def _fetch_one(
    video: dict,
    sem: asyncio.Semaphore,
    fetch_timeout: float,
    db_path: str,
    quiet: bool,
) -> dict:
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

    vid_start = time.perf_counter()
    try:
        async with sem:
            # Small jitter prevents a thundering herd of simultaneous requests on one IP
            await asyncio.sleep(random.uniform(0.05, 0.20))
            vid_start = time.perf_counter()
            transcript, lang = await asyncio.wait_for(
                asyncio.to_thread(fetch_transcript_api, video["id"]),
                timeout=fetch_timeout,
            )
        video["transcript"] = transcript
        video["lang"] = lang
        video["fetch_status"] = "fetched"
        save_cached_transcript(video, transcript, lang=lang, db_path=db_path)
        index_transcript_chunks(video["id"], transcript, lang=lang, db_path=db_path)
        _log(
            f"  [{video['id']}] ({lang}) {len(transcript)} snippets in {time.perf_counter() - vid_start:.2f}s",
            quiet=quiet,
        )
    except PERMANENT_TRANSCRIPT_ERRORS as exc:
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = "no_captions"
        save_cached_transcript(video, [], lang="none", db_path=db_path)
        _log(
            f"  [{video['id']}] no captions ({type(exc).__name__}, cached) in {time.perf_counter() - vid_start:.2f}s",
            quiet=quiet,
        )
    except asyncio.CancelledError:
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = "cancelled_early"
        raise
    except Exception as exc:
        video["transcript"] = []
        video["lang"] = "none"
        video["fetch_status"] = f"transient:{type(exc).__name__}"
        _log(
            f"  [{video['id']}] transient failure ({type(exc).__name__}) in {time.perf_counter() - vid_start:.2f}s",
            quiet=quiet,
        )
    return video


def build_fts5_or_query(query: str) -> str:
    all_tokens = re.findall(r"\w+", query.lower(), flags=re.UNICODE)
    tokens = [t for t in all_tokens if len(t) > 1 and t not in STOPWORDS]
    if not tokens:
        tokens = all_tokens
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens)


_build_fts5_or_query = build_fts5_or_query


def search_transcript_chunks(
    query: str,
    limit: int = 200,
    db_path: str = DB_PATH,
    lang: str | None = "en",
    video_ids: list[str] | None = None,
) -> list[dict]:
    fts_query = build_fts5_or_query(query)
    if not fts_query:
        return []

    where_clauses = ["transcript_chunks MATCH ?"]
    params: list[object] = [fts_query]

    if lang is not None:
        where_clauses.append("c.lang LIKE ?")
        params.append(f"{lang}%")

    if video_ids:
        placeholders = ",".join("?" for _ in video_ids)
        where_clauses.append(f"c.video_id IN ({placeholders})")
        params.extend(video_ids)

    params.append(limit)
    sql = f"""
        SELECT
            c.video_id,
            c.lang,
            t.title,
            t.views,
            t.timestamp,
            c.start_sec,
            c.end_sec,
            -bm25(transcript_chunks) AS bm25_score,
            snippet(transcript_chunks, 0, '[', ']', '...', 14) AS matched_snippet
        FROM transcript_chunks AS c
        JOIN transcripts AS t ON t.video_id = c.video_id
        WHERE {" AND ".join(where_clauses)}
        ORDER BY bm25(transcript_chunks) ASC
        LIMIT ?
    """
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            print(f"FTS5 search error: {exc}", file=sys.stderr)
            return []
    return [dict(r) for r in rows]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def score_blend_results(
    results: list[dict],
    weights: tuple[float, float, float] = (0.60, 0.25, 0.15),
    bm25_cap: float = 10.0,
    vpd_cap: float = 5000.0,
    recency_tau_days: float = 365.0,
    missing_ts_recency: float = 0.3,
    view_prior: float = 2500.0,
    low_view_floor: float = 0.2,
    now_ts: float | None = None,
) -> list[dict]:
    if not results:
        return []

    w_bm25, w_vpd, w_rec = weights
    now = time.time() if now_ts is None else now_ts
    log_vpd_cap = math.log1p(max(1e-9, vpd_cap))
    tau = max(1.0, recency_tau_days)
    prior = max(0.0, view_prior)
    floor = _clamp01(low_view_floor)

    max_raw_bm25 = max((max(0.0, float(r.get("bm25_score") or 0.0)) for r in results), default=0.0)
    effective_bm25_cap = max(1e-9, bm25_cap, max_raw_bm25)

    scored = []
    for r in results:
        raw_bm25 = max(0.0, float(r.get("bm25_score") or 0.0))
        views = max(0, int(r.get("views") or 0))
        ts = r.get("timestamp")

        if ts:
            age_days = max(1.0, (now - float(ts)) / 86400.0)
            vpd = views / age_days
            rec_norm = _clamp01(math.exp(-age_days / tau))
        else:
            vpd = views / 365.0
            rec_norm = _clamp01(missing_ts_recency)

        view_conf = 1.0 if prior == 0.0 else (views / (views + prior))
        rec_effective = rec_norm * view_conf
        bm25_norm = _clamp01(raw_bm25 / effective_bm25_cap)
        vpd_norm = _clamp01(math.log1p(vpd) / log_vpd_cap)

        raw_blend = (w_bm25 * bm25_norm) + (w_vpd * vpd_norm) + (w_rec * rec_effective)
        traction_mult = floor + (1.0 - floor) * view_conf

        item = dict(r)
        item["bm25_norm"] = bm25_norm
        item["vpd_norm"] = vpd_norm
        item["recency_norm"] = rec_effective
        item["view_conf"] = view_conf
        item["blend_score"] = raw_blend * traction_mult
        scored.append(item)

    scored.sort(key=lambda x: x["blend_score"], reverse=True)
    return scored


def score_rrf_results(results: list[dict], view_prior: float = 2500.0, rrf_k: int = 60) -> list[dict]:
    """Pipeline B Reciprocal Rank Fusion over BM25 rank + traction-metadata rank."""
    if not results:
        return []
    now = time.time()
    by_bm25 = sorted(results, key=lambda r: float(r.get("bm25_score") or 0.0), reverse=True)
    bm25_rank = {r["video_id"]: i for i, r in enumerate(by_bm25, 1)}

    def meta_score(r: dict) -> float:
        views = max(0, int(r.get("views") or 0))
        conf = views / (views + view_prior) if view_prior > 0 else 1.0
        ts = r.get("timestamp")
        age_days = max(1.0, (now - float(ts)) / 86400.0) if ts else 365.0
        rec = math.exp(-age_days / 365.0) if ts else 0.3
        return conf * (0.65 * math.log1p(views / age_days) + 0.35 * rec * 5.0)

    by_meta = sorted(results, key=meta_score, reverse=True)
    meta_rank = {r["video_id"]: i for i, r in enumerate(by_meta, 1)}
    max_rrf = 1.0 / (rrf_k + 1)

    scored = []
    for r in results:
        vid = r["video_id"]
        rrf = (0.65 / (rrf_k + bm25_rank[vid])) + (0.35 / (rrf_k + meta_rank[vid]))
        item = dict(r)
        item["blend_score"] = rrf / max_rrf
        scored.append(item)
    scored.sort(key=lambda x: x["blend_score"], reverse=True)
    return scored


def group_chunks_by_video(chunks: list[dict]) -> list[dict]:
    """Keep the single highest-BM25 chunk per video_id."""
    return select_distinct_moments(chunks, max_per_video=1)


def rank_videos(
    query: str,
    videos: list[dict] | None = None,
    scope_to_search: bool = True,
    lang: str | None = "en",
    limit: int = 200,
    db_path: str = DB_PATH,
) -> list[dict]:
    """Search FTS5 chunks, collapse to best chunk per video, and apply traction score blend."""
    video_ids = [v["id"] for v in videos] if (scope_to_search and videos is not None) else None
    if scope_to_search and videos is not None and not video_ids:
        return []
    raw_hits = search_transcript_chunks(
        query, limit=limit, db_path=db_path, lang=lang, video_ids=video_ids
    )
    return score_blend_results(group_chunks_by_video(raw_hits))


async def fetch_one(
    video: dict,
    sem: asyncio.Semaphore,
    fetch_timeout: float = 6.0,
    db_path: str = DB_PATH,
    quiet: bool = False,
) -> dict:
    return await _fetch_one(video, sem, fetch_timeout=fetch_timeout, db_path=db_path, quiet=quiet)


async def fetch_candidates(
    query: str,
    max_results: int = 12,
    max_concurrency: int = 5,
    fetch_timeout: float = 6.0,
    db_path: str = DB_PATH,
    quiet: bool = False,
) -> list[dict]:
    """Search candidate videos and populate/index their transcripts concurrently."""
    init_db(db_path)
    if check_invidious_is_up():
        try:
            videos = search_with_invidious(query, max_results=max_results)
        except Exception:
            videos = search_with_ytdlp(query, max_results=max_results)
    else:
        videos = search_with_ytdlp(query, max_results=max_results)

    sem = asyncio.Semaphore(max_concurrency)
    await asyncio.gather(
        *(_fetch_one(v, sem, fetch_timeout=fetch_timeout, db_path=db_path, quiet=quiet) for v in videos)
    )
    return videos


def select_distinct_moments(
    chunks: list[dict],
    max_per_video: int = 1,
    min_gap_sec: float = 90.0,
) -> list[dict]:
    """When max_per_video == 1, collapses to best chunk per video; when >1, Pipeline E moments."""
    sorted_chunks = sorted(chunks, key=lambda c: float(c.get("bm25_score") or 0.0), reverse=True)
    chosen_by_vid: dict[str, list[dict]] = {}
    selected: list[dict] = []
    for ch in sorted_chunks:
        vid = ch["video_id"]
        prev = chosen_by_vid.get(vid, [])
        if len(prev) >= max_per_video:
            continue
        start = float(ch.get("start_sec") or 0.0)
        if any(abs(start - float(p.get("start_sec") or 0.0)) < min_gap_sec for p in prev):
            continue
        prev.append(ch)
        chosen_by_vid[vid] = prev
        selected.append(ch)
    return selected


_NON_EN_AUDIO_RE = re.compile(
    r"\b("
    r"in\s+hindi|hindi\s+tutorial|hindi\s*/\s*urdu|urdu\s*/\s*hindi|in\s+urdu|"
    r"in\s+tamil|in\s+telugu|in\s+bengali|in\s+bangla|in\s+malayalam|"
    r"in\s+kannada|in\s+marathi|in\s+gujarati|in\s+punjabi|"
    r"in\s+spanish|en\s+espa[ñn]ol|in\s+french|in\s+german|in\s+arabic|"
    r"in\s+portuguese|in\s+russian|in\s+japanese|in\s+korean"
    r")\b|\[\s*hindi\s*\]|\(\s*hindi\s*\)",
    re.IGNORECASE,
)

# Non-Latin scripts strongly indicating non-English audio when present in a video title
_NON_LATIN_SCRIPT_RE = re.compile(r"[\u0900-\u0DFF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")

_PROMO_LINE_RE = re.compile(
    r"(https?://\S+|www\.\S+|@\w+|"
    r"\b(instagram|twitter|facebook|discord|telegram|linkedin|tiktok|patreon|udemy|coursera|"
    r"coupon|discount|limited\s+time|use\s+code|affiliate|sponsor|subscribe|follow\s+me|"
    r"like\s+and\s+share|check\s+out|join\s+my|buy\s+me\s+a\s+coffee|%\s*off)\b)",
    re.IGNORECASE,
)

_CHAPTER_RE = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\s*[-–—:|]?\s*(.+?)\s*$")


def _looks_non_english_spoken(title: str = "", description: str = "", channel: str = "") -> bool:
    """Detect non-English-spoken lectures that carry English subtitles/captions."""
    title_str = title or ""
    if _NON_LATIN_SCRIPT_RE.search(title_str):
        return True
    if _NON_EN_AUDIO_RE.search(title_str):
        return True
    # Check first ~250 chars of description for explicit "explained in Hindi" tags
    desc_head = (description or "")[:250]
    if _NON_EN_AUDIO_RE.search(desc_head):
        return True
    return False


def _query_tokens(query: str) -> list[str]:
    all_tokens = re.findall(r"\w+", query.lower(), flags=re.UNICODE)
    tokens = [t for t in all_tokens if len(t) > 1 and t not in STOPWORDS]
    return tokens or all_tokens


def _find_best_chapter(description: str, query_tokens: list[str]) -> tuple[int, str] | None:
    """Parse YouTube chapter timestamps (e.g. `01:23 Block Scope`) and return best matching chapter."""
    if not description or not query_tokens:
        return None
    best_score = 0
    best: tuple[int, str] | None = None
    for line in description.splitlines():
        m = _CHAPTER_RE.match(line)
        if not m:
            continue
        hours = int(m.group(1) or 0)
        mins = int(m.group(2))
        secs = int(m.group(3))
        label = m.group(4).strip()
        if not label or mins >= 60 or secs >= 60:
            continue
        label_lower = label.lower()
        hits = sum(1 for t in query_tokens if t in label_lower)
        if hits > best_score:
            best_score = hits
            best = (hours * 3600 + mins * 60 + secs, label)
    return best


def _clean_description_excerpt(description: str, fallback: str = "") -> str:
    """Strip URLs, social handles, and coupon/promo boilerplate from fallback descriptions."""
    if not description:
        return fallback.strip()
    clean_lines: list[str] = []
    for raw_line in description.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _PROMO_LINE_RE.search(line):
            continue
        if _CHAPTER_RE.match(line):
            continue
        # Skip divider lines like "-----------"
        if len(re.sub(r"[^A-Za-z0-9]", "", line)) < 3:
            continue
        clean_lines.append(line)
    cleaned = " ".join(clean_lines).strip()
    return cleaned if cleaned else fallback.strip()


def _rank_metadata_fallback(query: str, blocked_videos: list[dict]) -> list[dict]:
    """Pipeline A fallback for videos whose transcripts hit transient IpBlocked / timeout."""
    fts_query = build_fts5_or_query(query)
    q_tokens = _query_tokens(query)
    if not blocked_videos or not fts_query:
        return []

    # If Invidious gave blank descriptions, try enriching descriptions via yt-dlp flat search
    if all(not v.get("description") for v in blocked_videos):
        try:
            yt_meta = {x["id"]: x for x in search_with_ytdlp(query, max_results=len(blocked_videos) + 3)}
            for v in blocked_videos:
                if v["id"] in yt_meta and yt_meta[v["id"]].get("description"):
                    v["description"] = yt_meta[v["id"]]["description"]
        except Exception:
            pass

    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE VIRTUAL TABLE meta_fts USING fts5(
                title,
                description,
                channel,
                video_id UNINDEXED,
                tokenize = 'porter unicode61'
            )
            """
        )
        conn.executemany(
            "INSERT INTO meta_fts (title, description, channel, video_id) VALUES (?, ?, ?, ?)",
            [(v.get("title") or "", v.get("description") or "", v.get("channel") or "", v["id"]) for v in blocked_videos],
        )
        rows = conn.execute(
            """
            SELECT
                video_id,
                -bm25(meta_fts, 3.0, 1.5, 0.5) AS bm25_score,
                snippet(meta_fts, 1, '[', ']', '...', 14) AS desc_snip
            FROM meta_fts
            WHERE meta_fts MATCH ?
            ORDER BY bm25(meta_fts, 3.0, 1.5, 0.5) ASC
            """,
            (fts_query,),
        ).fetchall()

    by_id = {v["id"]: v for v in blocked_videos}
    raw_hits = []
    for r in rows:
        meta = by_id[r["video_id"]]
        title = meta.get("title") or ""
        desc = meta.get("description") or ""
        chan = meta.get("channel") or ""

        # BM25 can return 0.0 when the fallback pool is tiny or a token hits every row.
        # Add a weighted token-coverage floor so real title matches always score positively.
        bm25_val = float(r["bm25_score"] or 0.0)
        if q_tokens:
            title_l = title.lower()
            body_l = f"{desc} {chan}".lower()
            title_hits = sum(1 for t in q_tokens if t in title_l)
            body_hits = sum(1 for t in q_tokens if t in body_l)
            coverage_score = 3.0 * (title_hits / len(q_tokens)) * 3.0 + (body_hits / len(q_tokens)) * 2.0
            bm25_val = max(bm25_val, coverage_score)

        # Parse chapter timestamps from description when captions are unavailable
        best_ch = _find_best_chapter(desc, q_tokens)
        start_sec = float(best_ch[0]) if best_ch else 0.0
        clean_desc = _clean_description_excerpt(desc, fallback=title)
        snip = f"Chapter: {best_ch[1]}" if best_ch else clean_desc

        raw_hits.append(
            {
                "video_id": r["video_id"],
                "lang": "meta",
                "title": title,
                "views": meta.get("views"),
                "timestamp": meta.get("upload_date"),
                "start_sec": start_sec,
                "end_sec": start_sec,
                "bm25_score": bm25_val,
                "matched_snippet": snip[:240],
                "clean_excerpt": clean_desc,
                "match_source": "metadata_fallback",
            }
        )

    blended = score_blend_results(raw_hits)
    # Apply conservative 0.85 confidence factor so verified transcript hits rank slightly ahead
    for item in blended:
        item["blend_score"] *= 0.85
    return blended


def _apply_optional_reranker(query: str, candidates: list[dict], quiet: bool = False) -> list[dict]:
    """Pipeline D optional Stage-2 Cross-Encoder reranker on top candidates (Apple Silicon MPS)."""
    if not candidates or not ML_PYTHON.exists():
        return candidates

    worker = """
import json, math, sys, torch
from sentence_transformers import CrossEncoder
payload = json.loads(sys.stdin.read())
device = "mps" if torch.backends.mps.is_available() else "cpu"
try:
    model = CrossEncoder(payload["model"], device=device, local_files_only=True)
except Exception:
    model = CrossEncoder(payload["model"], device=device)
pairs = [(payload["query"], f"{it['title']}. {it['excerpt'][:1600]}") for it in payload["items"]]
logits = model.predict(pairs, show_progress_bar=False)
probs = [1.0 / (1.0 + math.exp(-float(s))) for s in logits]
print(json.dumps(probs))
"""
    payload = {
        "model": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "query": query,
        "items": [
            {"title": c.get("title") or "", "excerpt": c.get("excerpt") or c.get("matched_snippet") or ""}
            for c in candidates
        ],
    }
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(ML_PYTHON), "-c", worker],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        _log(f"Reranker skipped ({proc.stderr.strip().splitlines()[-1] if proc.stderr else 'error'})", quiet=quiet)
        return candidates

    probs = json.loads(proc.stdout.strip().splitlines()[-1])
    _log(f"Cross-encoder reranked {len(candidates)} items in {time.perf_counter() - t0:.2f}s", quiet=quiet)
    out = []
    for c, prob in zip(candidates, probs):
        item = dict(c)
        item["rerank_prob"] = round(float(prob), 4)
        item["blend_score"] = 0.70 * float(prob) + 0.30 * float(c["blend_score"])
        out.append(item)
    out.sort(key=lambda x: x["blend_score"], reverse=True)
    return out


async def _search_and_rank_async(
    query: str,
    max_results: int = 12,
    top_k: int = 5,
    max_concurrency: int = 3,
    fetch_timeout: float = 6.0,
    early_exit_hits: int | None = None,
    window_sec: float | None = 180.0,
    max_excerpt_chars: int = 1800,
    scope_to_search: bool = True,
    lang: str | None = "en",
    min_views: int = 0,
    use_rrf: bool = False,
    moments_per_video: int = 1,
    use_rerank: bool = False,
    db_path: str = DB_PATH,
    quiet: bool = False,
) -> dict:
    init_db(db_path)
    t_total0 = time.perf_counter()

    # 1. Search candidate videos
    t_search0 = time.perf_counter()
    search_source = "yt-dlp"
    if check_invidious_is_up():
        try:
            videos = search_with_invidious(query, max_results=max_results)
            search_source = "invidious"
        except Exception:
            _log("Invidious search failed; falling back to yt-dlp...", quiet=quiet)
            videos = search_with_ytdlp(query, max_results=max_results)
    else:
        _log("Invidious offline; using yt-dlp search...", quiet=quiet)
        videos = search_with_ytdlp(query, max_results=max_results)
    search_sec = time.perf_counter() - t_search0
    _log(f"Search ({search_source}) took {search_sec:.2f}s ({len(videos)} candidates)", quiet=quiet)

    # 2. Pipeline F: Concurrent streaming fetch with per-video timeout + optional early exit
    t_fetch0 = time.perf_counter()
    sem = asyncio.Semaphore(max_concurrency)
    tasks = [
        asyncio.create_task(_fetch_one(v, sem, fetch_timeout=fetch_timeout, db_path=db_path, quiet=quiet))
        for v in videos
    ]

    arrived: list[dict] = []
    confident_ids: set[str] = set()
    cancelled_early = 0
    consecutive_blocks = 0
    circuit_broken = False

    try:
        for coro in asyncio.as_completed(tasks):
            try:
                v = await coro
            except asyncio.CancelledError:
                continue
            arrived.append(v)

            status = str(v.get("fetch_status", ""))
            if status in ("transient:IpBlocked", "transient:RequestBlocked"):
                consecutive_blocks += 1
                if consecutive_blocks >= 2 and not circuit_broken:
                    # Circuit breaker: stop hammering YouTube once IP throttling is confirmed
                    circuit_broken = True
                    _log("Circuit breaker tripped (IpBlocked); routing remaining videos to metadata fallback.", quiet=quiet)
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                            cancelled_early += 1
                    break
            elif status == "fetched":
                consecutive_blocks = 0

            if early_exit_hits and v.get("transcript"):
                partial_chunks = search_transcript_chunks(
                    query,
                    limit=100,
                    db_path=db_path,
                    lang=lang,
                    video_ids=[x["id"] for x in arrived],
                )
                partial_ranked = score_blend_results(select_distinct_moments(partial_chunks, max_per_video=1))
                for h in partial_ranked:
                    if h["blend_score"] >= 0.45 and (h.get("views") or 0) >= max(1000, min_views):
                        confident_ids.add(h["video_id"])
                if len(confident_ids) >= early_exit_hits:
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                            cancelled_early += 1
                    break
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)

    # Mark any circuit-broken cancelled videos as transient so metadata fallback picks them up
    if circuit_broken:
        for v in videos:
            if v.get("fetch_status") == "cancelled_early":
                v["fetch_status"] = "transient:IpBlocked"

    fetch_sec = time.perf_counter() - t_fetch0

    # 3. Rank indexed transcript chunks
    t_rank0 = time.perf_counter()
    video_by_id = {v["id"]: v for v in videos}
    target_ids = [v["id"] for v in videos] if scope_to_search else None

    raw_chunks = search_transcript_chunks(
        query,
        limit=300,
        db_path=db_path,
        lang=lang,
        video_ids=target_ids,
    )
    distinct = select_distinct_moments(raw_chunks, max_per_video=max(1, moments_per_video))
    for item in distinct:
        item["match_source"] = "transcript"

    # Strict English-spoken filter: drop videos that have English captions over non-English audio
    if lang == "en":
        distinct = [
            item for item in distinct
            if not _looks_non_english_spoken(
                item.get("title") or "",
                (video_by_id.get(item["video_id"]) or {}).get("description") or "",
                (video_by_id.get(item["video_id"]) or {}).get("channel") or "",
            )
        ]

    # Explicit --min-views filter when requested
    if min_views > 0:
        distinct = [item for item in distinct if (item.get("views") or 0) >= min_views]

    ranked = score_rrf_results(distinct) if (use_rrf and moments_per_video == 1) else score_blend_results(distinct)

    # 4. Pipeline A Resilience Fallback for transiently blocked videos (IpBlocked / timeout / SSL)
    transient_blocked = [
        v for v in videos
        if str(v.get("fetch_status", "")).startswith("transient:")
    ]
    if transient_blocked and (len(ranked) < top_k):
        fb_pool = transient_blocked
        if lang == "en":
            fb_pool = [
                v for v in fb_pool
                if not _looks_non_english_spoken(v.get("title") or "", v.get("description") or "", v.get("channel") or "")
            ]
        if min_views > 0:
            fb_pool = [v for v in fb_pool if (v.get("views") or 0) >= min_views]
        if fb_pool:
            _log(
                f"Applying metadata BM25 fallback for {len(fb_pool)} transiently blocked video(s)...",
                quiet=quiet,
            )
            already_ids = {r["video_id"] for r in ranked}
            fallback_hits = [
                f for f in _rank_metadata_fallback(query, fb_pool)
                if f["video_id"] not in already_ids
            ]
            ranked.extend(fallback_hits)
            ranked.sort(key=lambda x: x["blend_score"], reverse=True)

    # 5. Build ~180s AI/human payload excerpts around best hit timestamps
    stage_candidates = ranked[: max(top_k, 6 if use_rerank else top_k)]
    enriched = []
    for h in stage_candidates:
        vid = h["video_id"]
        meta = video_by_id.get(vid, {})
        start_s = int(h.get("start_sec") or 0)
        end_s = int(h.get("end_sec") or 0)
        url = f"https://www.youtube.com/watch?v={vid}" + (f"&t={start_s}s" if start_s > 0 else "")

        if h.get("match_source") == "transcript":
            mid = ((h.get("start_sec") or 0.0) + (h.get("end_sec") or 0.0)) / 2.0
            ctx = get_context_window(vid, mid, window_sec=window_sec, db_path=db_path)
            excerpt = " ".join((s.get("text") or "").strip() for s in ctx).strip()
        else:
            excerpt = (h.get("clean_excerpt") or _clean_description_excerpt(meta.get("description") or "", h.get("matched_snippet") or "")).strip()

        excerpt = re.sub(r"\s+", " ", excerpt)
        if max_excerpt_chars > 0 and len(excerpt) > max_excerpt_chars:
            excerpt = excerpt[:max_excerpt_chars].rsplit(" ", 1)[0] + "..."

        enriched.append(
            {
                "video_id": vid,
                "title": h.get("title") or meta.get("title") or "",
                "channel": meta.get("channel") or "",
                "url": url,
                "duration_sec": meta.get("duration"),
                "views": h.get("views"),
                "upload_timestamp": h.get("timestamp") or meta.get("upload_date"),
                "lang": h.get("lang") or meta.get("lang") or "unknown",
                "match_source": h.get("match_source", "transcript"),
                "start_sec": start_s,
                "end_sec": end_s,
                "blend_score": round(float(h["blend_score"]), 4),
                "bm25_score": round(float(h.get("bm25_score") or 0.0), 3),
                "matched_snippet": re.sub(r"\s+", " ", (h.get("matched_snippet") or "")).strip(),
                "excerpt": excerpt,
            }
        )

    if use_rerank and enriched:
        enriched = _apply_optional_reranker(query, enriched, quiet=quiet)
        for item in enriched:
            item["blend_score"] = round(float(item["blend_score"]), 4)

    final_results = enriched[:top_k]
    rank_sec = time.perf_counter() - t_rank0

    return {
        "query": query,
        "search_source": search_source,
        "candidates_searched": len(videos),
        "transient_blocked_count": len(transient_blocked),
        "cancelled_early_count": cancelled_early,
        "timings_sec": {
            "search": round(search_sec, 3),
            "fetch": round(fetch_sec, 3),
            "rank": round(rank_sec, 4),
            "total": round(time.perf_counter() - t_total0, 3),
        },
        "results": final_results,
    }


def search_and_rank(**kwargs) -> dict:
    """Synchronous entry point wrapping `_search_and_rank_async`."""
    return asyncio.run(_search_and_rank_async(**kwargs))
