"""SQLite + FTS5 cache layer for `ytsift`.

Stores raw transcript JSON (and permanent caption misses like `TranscriptsDisabled`)
alongside an overlapping full-video FTS5 chunk index (`porter unicode61`) so repeated
queries run locally in milliseconds without re-hitting YouTube.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time

DB_PATH = os.environ.get(
    "YTSIFT_DB_PATH",
    str(Path.home() / ".cache" / "ytsift" / "transcripts.db"),
)
DEFAULT_NON_EN_SKIP_TTL_SEC = float(os.environ.get("YTSIFT_NON_EN_TTL_SEC", str(30 * 86400)))
NEEDS_SEARCH_VIDEO_ID = "__needs_search__"


def init_db(db_path: str = DB_PATH) -> None:
    """Create tables (and safely migrate older schemas missing `lang`)."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transcripts (
                video_id TEXT PRIMARY KEY,
                title TEXT,
                channel TEXT,
                duration INTEGER,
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
        if "channel" not in cols:
            conn.execute("ALTER TABLE transcripts ADD COLUMN channel TEXT")
        if "duration" not in cols:
            conn.execute("ALTER TABLE transcripts ADD COLUMN duration INTEGER")

        # Backfill missing durations from cached transcript timestamps (fast no-op once populated)
        missing_dur = conn.execute(
            "SELECT video_id, transcript_json FROM transcripts "
            "WHERE duration IS NULL AND transcript_json IS NOT NULL AND length(transcript_json) > 2"
        ).fetchall()
        if missing_dur:
            updates = []
            for vid_id, tr_json in missing_dur:
                try:
                    est = _estimate_duration_from_transcript(json.loads(tr_json))
                except Exception:
                    est = None
                if est is not None:
                    updates.append((est, vid_id))
            if updates:
                conn.executemany("UPDATE transcripts SET duration = ? WHERE video_id = ?", updates)

        chunk_cols = {row[1] for row in conn.execute("PRAGMA table_info(transcript_chunks)")}
        if chunk_cols and "lang" not in chunk_cols:
            # FTS5 tables cannot be ALTERed; rebuild automatically from cached transcripts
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
        # Tracks normalized description sentences per channel across videos so repeated
        # channel templates/bios are detected mathematically (zero hardcoded phrase lists).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS channel_sentence_fingerprints (
                channel TEXT NOT NULL,
                sentence_hash TEXT NOT NULL,
                video_id TEXT NOT NULL,
                PRIMARY KEY (channel, sentence_hash, video_id)
            )
            """
        )
        # Tracks candidate videos for incomplete / throttled queries so `--resume` and
        # `ytsift worker` can finish pending candidates without re-searching YouTube.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_fetches (
                query TEXT NOT NULL,
                video_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                metadata_json TEXT NOT NULL,
                lang TEXT,
                min_views INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                queries_json TEXT,
                requested_at REAL,
                PRIMARY KEY (query, video_id)
            )
            """
        )
        pf_cols = {row[1] for row in conn.execute("PRAGMA table_info(pending_fetches)")}
        if "queries_json" not in pf_cols:
            conn.execute("ALTER TABLE pending_fetches ADD COLUMN queries_json TEXT")
        if "requested_at" not in pf_cols:
            conn.execute("ALTER TABLE pending_fetches ADD COLUMN requested_at REAL")
            conn.execute("UPDATE pending_fetches SET requested_at = updated_at WHERE requested_at IS NULL")
        # Caches non-English / auto-dubbed track detections with an explicit TTL so repeat
        # English searches don't re-hit YouTube, while `--all-langs` bypasses this table.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS non_english_skips (
                video_id TEXT PRIMARY KEY,
                detected_lang TEXT NOT NULL,
                checked_at REAL NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )


def save_non_english_skip(
    video_id: str,
    detected_lang: str,
    ttl_sec: float = DEFAULT_NON_EN_SKIP_TTL_SEC,
    db_path: str = DB_PATH,
    now: float | None = None,
) -> None:
    """Record a non-English/auto-dub skip with an expiry without touching `transcripts`."""
    cur = time.time() if now is None else now
    expires_at = cur + max(1.0, float(ttl_sec))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO non_english_skips (video_id, detected_lang, checked_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (video_id, detected_lang or "unknown", cur, expires_at),
        )


def get_cached_non_english_skip(
    video_id: str,
    db_path: str = DB_PATH,
    now: float | None = None,
) -> str | None:
    """Return `detected_lang` if an unexpired non-English skip exists; prune if expired."""
    cur = time.time() if now is None else now
    with closing(sqlite3.connect(db_path)) as conn, conn:
        row = conn.execute(
            "SELECT detected_lang, expires_at FROM non_english_skips WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if row is None:
            return None
        detected_lang, expires_at = row[0], float(row[1])
        if cur >= expires_at:
            conn.execute("DELETE FROM non_english_skips WHERE video_id = ?", (video_id,))
            return None
        return str(detected_lang)


def save_needs_search_query(
    query: str,
    queries: list[str] | None = None,
    lang: str | None = "en",
    min_views: int = 0,
    max_results: int = 12,
    topic: str | None = None,
    trusted_channels: list[str] | None = None,
    requested_at: float | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Persist a user-requested query that obtained 0 search results (e.g. during cooldown)
    as `status='needs_search'` with all its phrasings so `--resume` or `worker` can search it later."""
    clean_q = (query or "").strip()
    if not clean_q:
        return
    init_db(db_path)
    now = time.time()
    req_ts = now if requested_at is None else float(requested_at)
    q_list = [q for q in (queries or []) if str(q).strip()] or [clean_q]
    q_json = json.dumps(q_list, ensure_ascii=False)
    meta = {
        "id": NEEDS_SEARCH_VIDEO_ID,
        "needs_search": True,
        "max_results": int(max_results),
        "topic": topic,
        "trusted_channels": list(trusted_channels or []),
        "requested_at": req_ts,
    }
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO pending_fetches
                (query, video_id, status, metadata_json, lang, min_views, updated_at, queries_json, requested_at)
            VALUES (?, ?, 'needs_search', ?, ?, ?, ?, ?, ?)
            """,
            (clean_q, NEEDS_SEARCH_VIDEO_ID, json.dumps(meta, ensure_ascii=False), lang, int(min_views), now, q_json, req_ts),
        )


def load_needs_search_meta(query: str, db_path: str = DB_PATH) -> dict | None:
    """Return saved search options if `query` currently has a `needs_search` entry, else None."""
    if not query:
        return None
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT metadata_json, lang, min_views, COALESCE(requested_at, updated_at)
            FROM pending_fetches
            WHERE query = ? AND status = 'needs_search'
            LIMIT 1
            """,
            (query,),
        ).fetchone()
    if not row:
        return None
    try:
        meta = json.loads(row[0])
    except ValueError:
        meta = {}
    meta["lang"] = row[1]
    meta["min_views"] = int(row[2] or 0)
    meta["requested_at"] = float(row[3])
    return meta


def save_query_candidates_state(
    query: str,
    done_videos: list[dict],
    pending_videos: list[dict],
    lang: str | None = "en",
    min_views: int = 0,
    queries: list[str] | None = None,
    requested_at: float | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Persist done & pending candidates and all search phrasings for `query`; clears if none pending."""
    now = time.time()
    req_ts = now if requested_at is None else float(requested_at)
    meta_keys = ("id", "title", "description", "channel", "duration", "views", "upload_date", "matched_queries")
    q_list = [q for q in (queries or []) if str(q).strip()] or ([query] if query else [])
    q_json = json.dumps(q_list, ensure_ascii=False)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        if not pending_videos:
            conn.execute("DELETE FROM pending_fetches WHERE query = ?", (query,))
            return
        # Clear any `needs_search` sentinel now that real candidate videos exist
        conn.execute(
            "DELETE FROM pending_fetches WHERE query = ? AND video_id = ?",
            (query, NEEDS_SEARCH_VIDEO_ID),
        )
        rows = []
        for status, group in (("done", done_videos), ("pending", pending_videos)):
            for v in group:
                vid = v.get("id")
                if not vid or vid == NEEDS_SEARCH_VIDEO_ID:
                    continue
                slim = {k: v.get(k) for k in meta_keys}
                rows.append((query, vid, status, json.dumps(slim), lang, int(min_views), now, q_json, req_ts))
        conn.executemany(
            """
            INSERT OR REPLACE INTO pending_fetches
                (query, video_id, status, metadata_json, lang, min_views, updated_at, queries_json, requested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def load_saved_query_phrasings(query: str, db_path: str = DB_PATH) -> list[str]:
    """Restore all saved search phrasings for a pending query."""
    if not query:
        return []
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT queries_json FROM pending_fetches
            WHERE query = ? AND queries_json IS NOT NULL
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (query,),
        ).fetchone()
    if row and row[0]:
        try:
            parsed = json.loads(row[0])
            if isinstance(parsed, list):
                cleaned = [str(x).strip() for x in parsed if str(x).strip()]
                if cleaned:
                    return cleaned
        except ValueError:
            pass
    return [query]


def load_query_candidates_state(
    query: str | None = None,
    db_path: str = DB_PATH,
) -> tuple[str | None, list[dict], list[dict], str | None, int]:
    """Load `(query, done_videos, pending_videos, lang, min_views)` for `--resume`.

    If `query` is None or empty, picks the most recently updated query with pending rows.
    """
    with closing(sqlite3.connect(db_path)) as conn:
        target_q = (query or "").strip()
        if not target_q:
            row = conn.execute(
                """
                SELECT query FROM pending_fetches
                WHERE status IN ('pending', 'needs_search')
                ORDER BY COALESCE(requested_at, updated_at) DESC, updated_at DESC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None, [], [], "en", 0
            target_q = row[0]

        rows = conn.execute(
            """
            SELECT status, metadata_json, lang, min_views
            FROM pending_fetches
            WHERE query = ?
            ORDER BY updated_at ASC
            """,
            (target_q,),
        ).fetchall()

    if not rows:
        return None, [], [], "en", 0

    done_vids: list[dict] = []
    pending_vids: list[dict] = []
    saved_lang = rows[0][2]
    saved_min_views = int(rows[0][3] or 0)
    for status, mjson, _, _ in rows:
        if status == "needs_search":
            continue
        meta = json.loads(mjson)
        if status == "pending":
            pending_vids.append(meta)
        else:
            done_vids.append(meta)
    return target_q, done_vids, pending_vids, saved_lang, saved_min_views


def list_pending_queries(db_path: str = DB_PATH) -> list[dict]:
    """Return every saved query that still has pending candidates or needs search, newest first."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT
                query,
                SUM(CASE WHEN status IN ('pending', 'needs_search') THEN 1 ELSE 0 END) AS pending_count,
                SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_count,
                COUNT(*) AS total_count,
                MAX(lang) AS lang,
                MAX(min_views) AS min_views,
                MAX(updated_at) AS updated_at,
                MAX(queries_json) AS queries_json,
                MAX(COALESCE(requested_at, updated_at)) AS requested_at,
                SUM(CASE WHEN status = 'needs_search' THEN 1 ELSE 0 END) AS needs_search_cnt
            FROM pending_fetches
            GROUP BY query
            HAVING SUM(CASE WHEN status IN ('pending', 'needs_search') THEN 1 ELSE 0 END) > 0
            ORDER BY MAX(COALESCE(requested_at, updated_at)) DESC, MAX(updated_at) DESC
            """
        ).fetchall()
    out: list[dict] = []
    for r in rows:
        q_main = str(r[0])
        phrasings = [q_main]
        if r[7]:
            try:
                parsed = json.loads(r[7])
                if isinstance(parsed, list):
                    cleaned = [str(x).strip() for x in parsed if str(x).strip()]
                    if cleaned:
                        phrasings = cleaned
            except ValueError:
                pass
        out.append(
            {
                "query": q_main,
                "queries": phrasings,
                "pending_count": int(r[1]),
                "done_count": int(r[2]),
                "total_count": int(r[3]),
                "needs_search": bool(r[9]),
                "lang": r[4],
                "min_views": int(r[5] or 0),
                "updated_at": float(r[6]),
                "requested_at": float(r[8]),
            }
        )
    return out


def remove_pending_query(query: str, db_path: str = DB_PATH) -> int:
    """Delete all `pending_fetches` rows for one query (keeps cached transcripts intact)."""
    init_db(db_path)
    target = (query or "").strip()
    if not target:
        return 0
    with closing(sqlite3.connect(db_path)) as conn, conn:
        cur = conn.execute("DELETE FROM pending_fetches WHERE query = ?", (target,))
        return int(cur.rowcount or 0)


def get_next_pending_candidate(
    db_path: str = DB_PATH,
    exclude: set[tuple[str, str]] | None = None,
) -> tuple[str, dict, str | None] | None:
    """Return `(query, video_meta, lang)` for the highest-priority pending item (newest topic first).

    Includes user-saved `needs_search` entries (`video_meta["needs_search"] == True`) so the
    worker can run the deferred search after cooldown without ever inventing queries.
    """
    init_db(db_path)
    skip = exclude or set()
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT query, video_id, status, metadata_json, lang, COALESCE(requested_at, updated_at)
            FROM pending_fetches
            WHERE status IN ('pending', 'needs_search')
            ORDER BY COALESCE(requested_at, updated_at) DESC, rowid ASC
            """
        ).fetchall()
    for q_name, vid_id, status, mjson, q_lang, req_ts in rows:
        if (q_name, vid_id) in skip:
            continue
        meta = json.loads(mjson)
        if status == "needs_search":
            meta["id"] = NEEDS_SEARCH_VIDEO_ID
            meta["needs_search"] = True
            meta["requested_at"] = float(req_ts)
        return str(q_name), meta, q_lang
    return None


def mark_pending_video_done(query: str, video_id: str, db_path: str = DB_PATH) -> int:
    """Mark one video `done` without altering `requested_at`; clears query when 0 pending remain.

    Returns the remaining pending count for `query`.
    """
    init_db(db_path)
    now = time.time()
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE pending_fetches SET status = 'done', updated_at = ? WHERE query = ? AND video_id = ?",
            (now, query, video_id),
        )
        rem = conn.execute(
            "SELECT COUNT(*) FROM pending_fetches WHERE query = ? AND status = 'pending'",
            (query,),
        ).fetchone()[0]
        if rem == 0:
            conn.execute("DELETE FROM pending_fetches WHERE query = ?", (query,))
        return int(rem)


def record_and_find_channel_templates(
    channel_sentences: list[tuple[str, str, str]],
    db_path: str = DB_PATH,
    min_videos: int = 2,
) -> set[tuple[str, str]]:
    """Record `(channel, sentence_norm, video_id)` observations and return the set of
    `(channel, sentence_norm)` pairs that repeat across `>= min_videos` distinct videos
    from the same channel (proven boilerplate templates).
    """
    if not channel_sentences:
        return set()
    rows = []
    hash_to_norm: dict[tuple[str, str], str] = {}
    channels: set[str] = set()
    for ch, norm, vid in channel_sentences:
        if not ch or not norm or not vid:
            continue
        ch_key = ch.strip().lower()
        h = hashlib.blake2b(norm.encode("utf-8"), digest_size=12).hexdigest()
        rows.append((ch_key, h, vid))
        hash_to_norm[(ch_key, h)] = norm
        channels.add(ch_key)

    if not rows:
        return set()

    templates: set[tuple[str, str]] = set()
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO channel_sentence_fingerprints (channel, sentence_hash, video_id)
            VALUES (?, ?, ?)
            """,
            rows,
        )
        placeholders = ",".join("?" for _ in channels)
        found = conn.execute(
            f"""
            SELECT channel, sentence_hash
            FROM channel_sentence_fingerprints
            WHERE channel IN ({placeholders})
            GROUP BY channel, sentence_hash
            HAVING COUNT(DISTINCT video_id) >= ?
            """,
            [*channels, min_videos],
        ).fetchall()
        for ch_key, h in found:
            norm = hash_to_norm.get((ch_key, h))
            if norm is not None:
                templates.add((ch_key, norm))
    return templates


def get_cached_transcript(video_id: str, db_path: str = DB_PATH) -> tuple[list[dict], str] | None:
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT transcript_json, lang FROM transcripts WHERE video_id = ?",
            (video_id,),
        ).fetchone()
    if row is not None:
        return json.loads(row[0]), (row[1] or "unknown")
    return None


def _estimate_duration_from_transcript(transcript: list[dict] | None) -> int | None:
    """Estimate video duration in seconds from the last transcript snippet when metadata omits it."""
    if not transcript:
        return None
    ends = [
        float(s["start"]) + max(0.0, float(s.get("duration") or 0.0))
        for s in transcript
        if isinstance(s, dict) and isinstance(s.get("start"), (int, float))
    ]
    if not ends:
        return None
    est = int(round(max(ends)))
    return est if est > 0 else None


def save_cached_transcript(
    video: dict,
    transcript: list[dict],
    lang: str = "unknown",
    db_path: str = DB_PATH,
) -> None:
    raw_dur = video.get("duration")
    dur = int(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else _estimate_duration_from_transcript(transcript)
    params = (
        video["id"],
        video.get("title"),
        video.get("channel") or None,
        dur,
        video.get("views"),
        video.get("upload_date"),
        lang,
        json.dumps(transcript),
    )
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute(
            """
            INSERT OR REPLACE INTO transcripts (video_id, title, channel, duration, views, timestamp, lang, transcript_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )


def update_video_metadata(video: dict, db_path: str = DB_PATH) -> None:
    """Keep title/channel/duration/views fresh on cache hits without wiping known values."""
    raw_dur = video.get("duration")
    dur = int(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else None
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute(
            "UPDATE transcripts SET title = ?, channel = COALESCE(NULLIF(?, ''), channel), "
            "duration = COALESCE(?, duration), "
            "views = ?, timestamp = COALESCE(?, timestamp) "
            "WHERE video_id = ?",
            (video.get("title"), video.get("channel") or "", dur, video.get("views"), video.get("upload_date"), video["id"]),
        )


def find_cached_trusted_videos(
    fts_query: str,
    trusted_channels: list[str],
    lang: str | None = "en",
    db_path: str = DB_PATH,
    limit: int = 20,
    query: str = "",
) -> list[dict]:
    """Find locally cached videos from trusted channels that genuinely match the topic."""
    if not fts_query or not trusted_channels:
        return []
    from .rank import passes_topic_relevance
    from .trusted import is_trusted_channel

    where_clauses = ["transcript_chunks MATCH ?", "t.channel IS NOT NULL", "t.channel != ''"]
    params: list[object] = [fts_query]
    if lang == "en":
        where_clauses.append("c.lang = ?")
        params.append("en")
    elif lang is not None:
        where_clauses.append("c.lang LIKE ?")
        params.append(f"{lang}%")

    sql = f"""
        SELECT DISTINCT t.video_id, t.title, t.channel, t.duration, t.views, t.timestamp, t.lang, t.transcript_json
        FROM transcript_chunks AS c
        JOIN transcripts AS t ON t.video_id = c.video_id
        WHERE {" AND ".join(where_clauses)}
        ORDER BY bm25(transcript_chunks) ASC
        LIMIT ?
    """
    params.append(max(limit * 4, 40))
    with closing(sqlite3.connect(db_path)) as conn:
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

    found: list[dict] = []
    seen: set[str] = set()
    for vid, title, channel, duration, views, ts, v_lang, tr_json in rows:
        if vid in seen:
            continue
        if not is_trusted_channel(channel, trusted_channels):
            continue
        tr_text = ""
        if query and tr_json:
            try:
                tr_list = json.loads(tr_json)
                tr_text = " ".join((s.get("text") or "") for s in tr_list if isinstance(s, dict))
                if duration is None:
                    duration = _estimate_duration_from_transcript(tr_list)
            except Exception:
                pass
        if query and not passes_topic_relevance(query, title or "", transcript_text=tr_text):
            continue
        seen.add(vid)
        found.append(
            {
                "id": vid,
                "title": title or "",
                "description": "",
                "channel": channel or "",
                "duration": duration,
                "views": views,
                "upload_date": ts,
                "lang": v_lang,
                "trusted_channel": True,
            }
        )
        if len(found) >= limit:
            break
    return found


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
    """Index 100% of a video's transcript as overlapping chunks so deep hits stay searchable."""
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
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("DELETE FROM transcript_chunks WHERE video_id = ?", (video_id,))
        conn.executemany(
            """
            INSERT INTO transcript_chunks (transcript, video_id, lang, start_sec, end_sec)
            VALUES (?, ?, ?, ?, ?)
            """,
            chunks,
        )


def _format_timestamp(seconds: int) -> str:
    m, s = divmod(max(0, int(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


_SAMPLE_STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "have", "they", "will", "would",
    "there", "their", "what", "about", "which", "when", "these", "those", "your",
    "them", "also", "just", "like", "more", "very", "because", "only", "here", "then",
    "into", "been", "were", "some", "than", "other", "going", "know", "okay", "right",
    "want", "make", "take", "come", "look", "need", "good", "well", "yeah", "actually",
    "really", "thing", "things", "video", "today", "everyone", "welcome", "hello",
    # Common Hindi function words
    "के", "का", "की", "में", "है", "हैं", "को", "से", "पर", "और", "यह", "एक",
    "कर", "कैसे", "क्या", "इस", "उस", "भी", "तो", "ही", "ने", "था", "थे", "थी",
}
_SAMPLE_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0900-\u097F\u0980-\u0DFF])+", re.UNICODE)


def _select_teaching_late_window(
    valid: list[dict],
    t0: float,
    t_end: float,
    span: float,
    win: float,
    mid_hi: float,
    query: str = "",
    title: str = "",
) -> tuple[float, float]:
    """Pick a 1-minute late window from the teaching portion via vocabulary coherence.

    Compares candidate late windows (68%–85% of span, stopping before final outro tail)
    against the lecture's own core teaching vocabulary (`title + query + 15%..68% body`)
    so sponsor reads, book/course plugs, and channel outros drop out structurally
    without hardcoded ad-phrase blocklists. Works for both Latin and Devanagari/Indic text.
    """
    # Build weighted core teaching vocabulary from title, query, and core body (15%..68%)
    core_lo = t0 + span * 0.15
    core_hi = t0 + span * 0.68
    body_counts: dict[str, int] = {}
    for s in valid:
        st = float(s["start"])
        if core_lo <= st <= core_hi:
            for tok in _SAMPLE_TOKEN_RE.findall((s.get("text") or "").lower()):
                if len(tok) >= 3 and tok not in _SAMPLE_STOPWORDS:
                    body_counts[tok] = body_counts.get(tok, 0) + 1

    core_vocab: dict[str, float] = {tok: 1.0 for tok, cnt in body_counts.items() if cnt >= 2}
    for tok in _SAMPLE_TOKEN_RE.findall((title or "").lower()):
        if len(tok) >= 2 and tok not in _SAMPLE_STOPWORDS:
            core_vocab[tok] = max(core_vocab.get(tok, 0.0), 2.5)
    for tok in _SAMPLE_TOKEN_RE.findall((query or "").lower()):
        if len(tok) >= 2 and tok not in _SAMPLE_STOPWORDS:
            core_vocab[tok] = max(core_vocab.get(tok, 0.0), 3.0)

    # Candidate late anchors inside the late teaching portion (~68%–85% of span on >=5m videos),
    # keeping clear of final 15% advert/promo/outro tails while never overlapping `middle`.
    max_hi = max(mid_hi + win, t0 + span * 0.85) if span >= 5.0 * win else t_end
    candidates: list[tuple[float, float, float]] = []
    for frac in (0.68, 0.74, 0.80):
        lo = max(mid_hi, t0 + span * frac - win / 2.0)
        hi = lo + win
        if hi > max_hi:
            hi = max_hi
            lo = max(mid_hi, hi - win)
        if hi - lo < win * 0.5:
            continue
        if candidates and abs(lo - candidates[-1][0]) < 15.0:
            continue
        candidates.append((lo, hi, frac))

    if not candidates:
        lo = max(mid_hi, t_end - win)
        return lo, t_end

    if not core_vocab:
        # Fallback to ~78% anchor when no repeated vocabulary could be extracted
        chosen = candidates[min(len(candidates) - 1, max(0, len(candidates) - 2))]
        return chosen[0], chosen[1]

    def _window_coherence(snips: list[dict]) -> float:
        toks = [
            t for t in _SAMPLE_TOKEN_RE.findall(" ".join((s.get("text") or "").lower() for s in snips))
            if len(t) >= 2
        ]
        if not toks:
            return 0.0
        weighted_hits = sum(core_vocab.get(t, 0.0) for t in toks)
        distinct_hits = len({t for t in toks if t in core_vocab})
        return (weighted_hits / max(15, len(toks))) + 0.05 * distinct_hits

    scored: list[tuple[float, float, float, float]] = []
    for lo, hi, frac in candidates:
        win_snips = [s for s in valid if lo <= float(s["start"]) <= hi]
        if not win_snips:
            continue
        mid_split = (lo + hi) / 2.0
        first_half = [s for s in win_snips if float(s["start"]) < mid_split]
        second_half = [s for s in win_snips if float(s["start"]) >= mid_split]
        whole_coh = _window_coherence(win_snips)
        if first_half and second_half:
            # Penalize windows whose second half drops into an outro/sponsor/promo
            min_half = min(_window_coherence(first_half), _window_coherence(second_half))
            coherence = 0.55 * whole_coh + 0.45 * min_half
        else:
            coherence = whole_coh
        scored.append((coherence, frac, lo, hi))

    if not scored:
        lo = max(mid_hi, t_end - win)
        return lo, t_end

    best_coh = max(x[0] for x in scored)
    # Among windows that sustain full teaching coherence (>= 88% of peak), prefer the latest one
    # so we capture genuine late teaching without straddling an outro/advert boundary.
    qualified = [x for x in scored if x[0] >= best_coh * 0.88]
    winner = max(qualified, key=lambda x: (x[1], x[0]))
    return winner[2], winner[3]


def get_transcript_samples(
    video_id: str,
    sample_sec: float = 60.0,
    max_sample_chars: int = 1000,
    db_path: str = DB_PATH,
    query: str = "",
    title: str = "",
) -> list[dict]:
    """Extract three 1-minute samples from early, middle, and late teaching portions with timestamps.

    For videos shorter than `3 * sample_sec`, partitions cleanly without duplicating text.
    For videos >= `4 * sample_sec`, selects the late window via core-vocabulary coherence
    so adverts, promos, and outros are skipped structurally in favor of actual late teaching.
    """
    cached = get_cached_transcript(video_id, db_path)
    if cached is None:
        return []
    transcript, _ = cached
    valid = sorted(
        (
            s for s in transcript
            if isinstance(s, dict) and isinstance(s.get("start"), (int, float)) and (s.get("text") or "").strip()
        ),
        key=lambda s: float(s["start"]),
    )
    if not valid:
        return []

    # Trim isolated trailing ASR/music blips separated by >15s of silence from real speech
    while (
        len(valid) >= 3
        and (float(valid[-1]["start"]) - float(valid[-2]["start"])) > 15.0
        and len((valid[-1].get("text") or "").split()) <= 3
    ):
        valid.pop()

    win = max(10.0, float(sample_sec))
    t0 = float(valid[0]["start"])
    t_end = max(float(s["start"]) + max(0.0, float(s.get("duration") or 0.0)) for s in valid)
    span = max(0.0, t_end - t0)

    if span <= win:
        windows = [("early", t0, t_end, True)]
    elif span <= 2.0 * win:
        mid = t0 + span / 2.0
        windows = [("early", t0, mid, False), ("late", mid, t_end, True)]
    elif span < 3.0 * win:
        third = span / 3.0
        windows = [
            ("early", t0, t0 + third, False),
            ("middle", t0 + third, t0 + 2.0 * third, False),
            ("late", t0 + 2.0 * third, t_end, True),
        ]
    else:
        early_lo, early_hi = t0, t0 + win
        mid_center = t0 + span * 0.48
        mid_lo = max(early_hi, mid_center - win / 2.0)
        mid_hi = mid_lo + win
        if span >= 4.0 * win:
            late_lo, late_hi = _select_teaching_late_window(
                valid, t0=t0, t_end=t_end, span=span, win=win, mid_hi=mid_hi, query=query, title=title
            )
        else:
            late_lo = max(mid_hi, t_end - win)
            late_hi = t_end
        windows = [
            ("early", early_lo, early_hi, False),
            ("middle", mid_lo, mid_hi, False),
            ("late", late_lo, late_hi, True),
        ]

    samples: list[dict] = []
    used_indices: set[int] = set()
    for pos, lo, hi, inclusive_hi in windows:
        picked_idx = [
            idx for idx, s in enumerate(valid)
            if idx not in used_indices
            and (lo <= float(s["start"]) <= hi if inclusive_hi else lo <= float(s["start"]) < hi)
        ]
        if not picked_idx:
            # Sparse captions inside that exact minute: pick nearest unused snippet within a window
            unused = [idx for idx in range(len(valid)) if idx not in used_indices]
            if unused:
                nearest = min(unused, key=lambda idx: abs(float(valid[idx]["start"]) - lo))
                anchor = float(valid[nearest]["start"])
                picked_idx = [
                    idx for idx in unused
                    if anchor <= float(valid[idx]["start"]) <= anchor + win
                ]
        if not picked_idx:
            continue

        used_indices.update(picked_idx)
        snips = [valid[idx] for idx in picked_idx]
        start_s = int(snips[0]["start"])
        last = snips[-1]
        end_s = int(float(last["start"]) + max(0.0, float(last.get("duration") or 0.0)))
        text = re.sub(r"\s+", " ", " ".join((s.get("text") or "").strip() for s in snips)).strip()
        if max_sample_chars > 0 and len(text) > max_sample_chars:
            text = text[:max_sample_chars].rsplit(" ", 1)[0] + "..."
        samples.append(
            {
                "position": pos,
                "start_sec": start_s,
                "end_sec": end_s,
                "timestamp": _format_timestamp(start_s),
                "url": f"https://www.youtube.com/watch?v={video_id}&t={start_s}s",
                "text": text,
            }
        )
    return samples


def get_context_window(
    video_id: str,
    center_sec: float,
    window_sec: float | None = 180.0,
    db_path: str = DB_PATH,
) -> list[dict]:
    """Return snippets within `window_sec` centered on `center_sec` (None = full transcript)."""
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
