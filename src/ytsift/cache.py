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

DB_PATH = os.environ.get(
    "YTSIFT_DB_PATH",
    str(Path.home() / ".cache" / "ytsift" / "transcripts.db"),
)


def init_db(db_path: str = DB_PATH) -> None:
    """Create tables (and safely migrate older schemas missing `lang`)."""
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
