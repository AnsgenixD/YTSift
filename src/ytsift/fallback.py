"""Metadata BM25 fallback when live YouTube caption fetches are transiently blocked.

Zero word/phrase blocklists — engineered structurally from IR principles:
1. Syntax-only normalization: strips raw URLs, `@handles`, and hashtag bursts (pure syntax).
2. Cross-video channel template fingerprinting (SQLite): any sentence repeating across >=2
   videos from the same channel is mathematically identified as boilerplate and dropped.
3. Positive query-anchored extractive scoring: scores remaining sentences by query-token
   overlap density; if zero sentences discuss the query, falls back cleanly to matched
   YouTube chapter timestamps or the video title instead of echoing generic channel bios.
"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re
import sqlite3
import time

from .cache import DB_PATH, record_and_find_channel_templates
from .events import log_event
from .fetch import is_in_cooldown, search_with_ytdlp
from .rank import build_fts5_or_query, query_tokens, score_blend_results

# Pure syntax patterns (URLs, handles, chapter timestamps, sentence splits) — NO phrase blocklists
_URL_OR_HANDLE_RE = re.compile(r"(?:https?://\S+|www\.\S+|@\w+)")
_CHAPTER_RE = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\s*[-–—:|]?\s*(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_UNICODE_WORD_RE = re.compile(r"(?:[^\W_]|[\u0900-\u097F\u0980-\u0DFF])+", re.UNICODE)


def _normalize_sentence(text: str) -> str:
    """Canonical lowercase token string used for cross-video channel boilerplate detection."""
    return " ".join(_UNICODE_WORD_RE.findall(text.lower()))


def _is_prose_sentence(text: str) -> bool:
    """Syntax-only prose check: rejects URL-only lines, dividers, and hashtag spam."""
    stripped = _URL_OR_HANDLE_RE.sub("", text).strip()
    words = stripped.split()
    if len(words) < 4:
        return False
    hash_words = sum(1 for w in words if w.startswith("#"))
    if hash_words / len(words) >= 0.4:
        return False
    alpha_chars = sum(1 for ch in stripped if ch.isalpha())
    return (alpha_chars / max(1, len(stripped))) >= 0.55


def _extract_prose_sentences(description: str) -> list[str]:
    sentences: list[str] = []
    for raw_line in (description or "").splitlines():
        line = raw_line.strip()
        if not line or _CHAPTER_RE.match(line):
            continue
        for sent in _SENTENCE_SPLIT_RE.split(line):
            sent = sent.strip()
            if _is_prose_sentence(sent):
                # Strip inline trailing URLs while preserving clean prose
                cleaned = re.sub(r"\s+", " ", _URL_OR_HANDLE_RE.sub("", sent)).strip(" -:|")
                if len(cleaned.split()) >= 4:
                    sentences.append(cleaned)
    return sentences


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
        label_l = label.lower()
        hits = sum(1 for t in q_tokens if t in label_l)
        if hits > best_score:
            best_score = hits
            best = (hours * 3600 + mins * 60 + secs, label)
    return best


def clean_description_excerpt(
    description: str,
    fallback: str = "",
    q_tokens: list[str] | None = None,
    channel: str = "",
    boilerplate_templates: set[tuple[str, str]] | None = None,
) -> str:
    """Positively extract query-relevant, non-template sentences from a video description.

    Drops:
    1. Non-prose syntax (URLs, dividers, hashtag clouds, chapter lines).
    2. Sentences mathematically identified as channel templates (`boilerplate_templates`).
    3. Sentences with zero overlap against `q_tokens` (automatically excludes any channel bio,
       promo blurb, or social plug regardless of phrasing!).
    """
    if not description:
        return fallback.strip()

    ch_key = (channel or "").strip().lower()
    templates = boilerplate_templates or set()
    candidates = [
        s for s in _extract_prose_sentences(description)
        if (ch_key, _normalize_sentence(s)) not in templates
    ]
    if not candidates:
        return fallback.strip()

    if q_tokens:
        scored: list[tuple[float, int, str]] = []
        for idx, sent in enumerate(candidates):
            s_words = set(_UNICODE_WORD_RE.findall(sent.lower()))
            # Prefix match handles simple plurals/stems (e.g. register <-> registers)
            hits = sum(
                1 for t in q_tokens
                if t in s_words or (len(t) >= 4 and any(w.startswith(t) for w in s_words))
            )
            if hits > 0:
                density = hits / max(5, len(s_words))
                scored.append((hits + density, idx, sent))
        if not scored:
            return fallback.strip()
        # Keep top relevant sentences in their original order
        scored.sort(key=lambda x: x[0], reverse=True)
        top_chosen = sorted(scored[:3], key=lambda x: x[1])
        return " ".join(x[2] for x in top_chosen).strip()

    return " ".join(candidates).strip()


_BLOCK_STATUSES = {"transient:IpBlocked", "transient:RequestBlocked", "transient:Cooldown"}


def rank_metadata_fallback(
    query: str,
    blocked_videos: list[dict],
    db_path: str = DB_PATH,
    allow_ytdlp_enrich: bool = True,
    cooldown_file: Path | None = None,
    log_path: str | Path | None = None,
) -> list[dict]:
    """Rank transiently blocked videos using Title + Description + Channel.

    Never calls `search_with_ytdlp` during an IP block or active cooldown so fallback
    ranking never adds direct YouTube traffic while the IP is throttled.
    """
    fts_query = build_fts5_or_query(query)
    q_tokens = query_tokens(query)
    if not blocked_videos or not fts_query:
        return []

    has_block_status = any(str(v.get("fetch_status", "")) in _BLOCK_STATUSES for v in blocked_videos)
    cd_active = is_in_cooldown() if cooldown_file is None else is_in_cooldown(cooldown_file=cooldown_file)
    can_enrich = allow_ytdlp_enrich and (not has_block_status) and (not cd_active)
    if all(not v.get("description") for v in blocked_videos):
        if can_enrich:
            t0 = time.perf_counter()
            try:
                yt_meta = {x["id"]: x for x in search_with_ytdlp(query, max_results=len(blocked_videos) + 3)}
                for v in blocked_videos:
                    if v["id"] in yt_meta and yt_meta[v["id"]].get("description"):
                        v["description"] = yt_meta[v["id"]]["description"]
                log_event(
                    step="fallback_ytdlp_enrich",
                    status="ok",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    detail=f"enriched={len(yt_meta)}",
                    log_path=log_path,
                )
            except Exception as exc:
                log_event(
                    step="fallback_ytdlp_enrich",
                    status="error",
                    error=exc,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    log_path=log_path,
                )
        else:
            log_event(
                step="fallback_ytdlp_enrich",
                status="skipped_blocked",
                detail=f"videos={len(blocked_videos)}",
                log_path=log_path,
            )

    # Discover channel-wide repeating description templates across videos (stored in SQLite)
    observations: list[tuple[str, str, str]] = []
    for v in blocked_videos:
        ch = v.get("channel") or ""
        if not ch or not v.get("description"):
            continue
        for sent in _extract_prose_sentences(v["description"]):
            norm = _normalize_sentence(sent)
            if norm:
                observations.append((ch, norm, v["id"]))
    boilerplate_templates = record_and_find_channel_templates(observations, db_path=db_path)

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
        clean_desc = clean_description_excerpt(
            desc,
            fallback=(f"Chapter: {best_ch[1]}" if best_ch else title),
            q_tokens=q_tokens,
            channel=chan,
            boilerplate_templates=boilerplate_templates,
        )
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
