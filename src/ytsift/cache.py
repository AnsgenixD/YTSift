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
import sqlite3
import time

DB_PATH = os.environ.get(
    "YTSIFT_DB_PATH",
    str(Path.home() / ".cache" / "ytsift" / "transcripts.db"),
)
DEFAULT_NON_EN_SKIP_TTL_SEC = float(os.environ.get("YTSIFT_NON_EN_TTL_SEC", str(30 * 86400)))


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
        # Tracks candidate videos for incomplete / throttled queries so `--resume` can
        # finish fetching pending candidates after cooldown without re-searching YouTube.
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
                PRIMARY KEY (query, video_id)
            )
            """
        )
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


def save_query_candidates_state(
    query: str,
    done_videos: list[dict],
    pending_videos: list[dict],
    lang: str | None = "en",
    min_views: int = 0,
    db_path: str = DB_PATH,
) -> None:
    """Persist done & pending candidates for `query`; clears the query if nothing is pending."""
    now = time.time()
    meta_keys = ("id", "title", "description", "channel", "duration", "views", "upload_date")
    with closing(sqlite3.connect(db_path)) as conn, conn:
        if not pending_videos:
            conn.execute("DELETE FROM pending_fetches WHERE query = ?", (query,))
            return
        rows = []
        for status, group in (("done", done_videos), ("pending", pending_videos)):
            for v in group:
                vid = v.get("id")
                if not vid:
                    continue
                slim = {k: v.get(k) for k in meta_keys}
                rows.append((query, vid, status, json.dumps(slim), lang, int(min_views), now))
        conn.executemany(
            """
            INSERT OR REPLACE INTO pending_fetches
                (query, video_id, status, metadata_json, lang, min_views, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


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
                WHERE status = 'pending'
                ORDER BY updated_at DESC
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
        meta = json.loads(mjson)
        if status == "pending":
            pending_vids.append(meta)
        else:
            done_vids.append(meta)
    return target_q, done_vids, pending_vids, saved_lang, saved_min_views


def list_pending_queries(db_path: str = DB_PATH) -> list[dict]:
    """Return every saved query that still has >=1 pending candidate, oldest-updated first."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT
                query,
                SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending_count,
                SUM(CASE WHEN status != 'pending' THEN 1 ELSE 0 END) AS done_count,
                COUNT(*) AS total_count,
                MAX(lang) AS lang,
                MAX(min_views) AS min_views,
                MAX(updated_at) AS updated_at
            FROM pending_fetches
            GROUP BY query
            HAVING SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) > 0
            ORDER BY MAX(updated_at) ASC
            """
        ).fetchall()
    return [
        {
            "query": str(r[0]),
            "pending_count": int(r[1]),
            "done_count": int(r[2]),
            "total_count": int(r[3]),
            "lang": r[4],
            "min_views": int(r[5] or 0),
            "updated_at": float(r[6]),
        }
        for r in rows
    ]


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
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute(
            """
            INSERT OR REPLACE INTO transcripts (video_id, title, views, timestamp, lang, transcript_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            params,
        )


def update_video_metadata(video: dict, db_path: str = DB_PATH) -> None:
    """Keep title/views fresh on cache hits since views drive the traction score."""
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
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
