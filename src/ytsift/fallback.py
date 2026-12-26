"""Metadata BM25 fallback when live YouTube caption fetches are transiently blocked.

Provides:
- Weighted FTS5 BM25 over `(title, description, channel)` with a token-coverage floor
  so small fallback pools never collapse to `bm25_score: 0.0`.
- Promo/social/coupon boilerplate stripping for clean excerpts.
- YouTube chapter timestamp parsing (`01:32 Block Scope`) for deep `&t=...s` links.
"""
from __future__ import annotations

from contextlib import closing
import re
import sqlite3

from .fetch import search_with_ytdlp
from .rank import build_fts5_or_query, query_tokens, score_blend_results

_PROMO_LINE_RE = re.compile(
    r"(https?://\S+|www\.\S+|@\w+|"
    r"\b(instagram|twitter|facebook|discord|telegram|linkedin|tiktok|patreon|udemy|coursera|"
    r"coupon|discount|limited\s+time|use\s+code|affiliate|sponsor|subscribe|follow\s+me|"
    r"like\s+and\s+share|check\s+out|join\s+my|buy\s+me\s+a\s+coffee|%\s*off)\b)",
    re.IGNORECASE,
)

_CHAPTER_RE = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\s*[-–—:|]?\s*(.+?)\s*$")


def find_best_chapter(description: str, q_tokens: list[str]) -> tuple[int, str] | None:
    """Return `(start_sec, chapter_label)` for the chapter matching the most query tokens."""
    if not description or not q_tokens:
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
        hits = sum(1 for t in q_tokens if t in label.lower())
        if hits > best_score:
            best_score = hits
            best = (hours * 3600 + mins * 60 + secs, label)
    return best


def clean_description_excerpt(description: str, fallback: str = "") -> str:
    """Strip URLs, social handles, chapter markers, and promo/coupon lines."""
    if not description:
        return fallback.strip()
    clean_lines: list[str] = []
    for raw_line in description.splitlines():
        line = raw_line.strip()
        if not line or _PROMO_LINE_RE.search(line) or _CHAPTER_RE.match(line):
            continue
        if len(re.sub(r"[^A-Za-z0-9]", "", line)) < 3:
            continue
        clean_lines.append(line)
    cleaned = " ".join(clean_lines).strip()
    return cleaned if cleaned else fallback.strip()


def rank_metadata_fallback(query: str, blocked_videos: list[dict]) -> list[dict]:
    """Rank transiently blocked videos using Title + Description + Channel."""
    fts_query = build_fts5_or_query(query)
    q_tokens = query_tokens(query)
    if not blocked_videos or not fts_query:
        return []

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
                -bm25(meta_fts, 3.0, 1.5, 0.5) AS bm25_score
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

        bm25_val = float(r["bm25_score"] or 0.0)
        if q_tokens:
            title_l = title.lower()
            body_l = f"{desc} {chan}".lower()
            title_hits = sum(1 for t in q_tokens if t in title_l)
            body_hits = sum(1 for t in q_tokens if t in body_l)
            coverage_score = 9.0 * (title_hits / len(q_tokens)) + 2.0 * (body_hits / len(q_tokens))
            bm25_val = max(bm25_val, coverage_score)

        best_ch = find_best_chapter(desc, q_tokens)
        start_sec = float(best_ch[0]) if best_ch else 0.0
        clean_desc = clean_description_excerpt(desc, fallback=title)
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
    for item in blended:
        item["blend_score"] *= 0.85
    return blended
