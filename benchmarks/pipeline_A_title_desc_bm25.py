"""Pipeline A — Title + Description Only (BM25 Zero-Transcript Baseline).

Why this exists:
- Downloads ZERO transcripts.
- Indexes only video titles, search description snippets, and channel names in an
  in-memory SQLite FTS5 table (`porter unicode61`, higher weight on title than description),
  then blends with the same view-confidence + recency signal.
- Every transcript-based pipeline (B-F) must beat this in quality to justify fetching captions.

Implementation detail discovered during testing:
- Invidious `/api/v1/search` returns `description=""` on search cards, whereas `yt-dlp`
  `extract_flat=True` returns YouTube's ~140-char description snippet. By default (`--source auto`),
  we use `yt-dlp` flat search for rich title+description snippets (and merge Invidious publish
  timestamps when Invidious is up).
"""
from __future__ import annotations

from contextlib import closing
import math
import re
import sqlite3
import time

from _shared import build_arg_parser, load_core, print_report


def _fetch_metadata_candidates(Code, query: str, max_results: int = 20, source: str = "auto") -> list[dict]:
    inv_map: dict[str, dict] = {}
    if source in ("auto", "invidious") and Code.check_invidious_is_up():
        try:
            for item in Code.search_with_invidious(query, max_results=max_results):
                inv_map[item["id"]] = item
        except Exception:
            pass

    if source == "invidious" and inv_map:
        return [dict(v, description="") for v in inv_map.values()]

    # yt-dlp flat search gives us title + ~140-char description snippet without opening watch pages
    import yt_dlp

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)

    candidates = []
    for e in info.get("entries") or []:
        if not e or not e.get("id"):
            continue
        vid = e["id"]
        inv = inv_map.get(vid, {})
        candidates.append(
            {
                "id": vid,
                "title": e.get("title") or inv.get("title") or "",
                "description": e.get("description") or "",
                "channel": e.get("channel") or e.get("uploader") or inv.get("channel") or "",
                "duration": e.get("duration") or inv.get("duration"),
                "views": e.get("view_count") if e.get("view_count") is not None else inv.get("views"),
                "upload_date": Code._ytdlp_upload_timestamp(e) or inv.get("upload_date"),
            }
        )
    return candidates


def run_pipeline(query: str, max_results: int = 20, source: str = "auto") -> dict:
    Code = load_core()
    t_total = time.perf_counter()

    # 1. Fetch metadata ONLY (no transcripts)
    t0 = time.perf_counter()
    candidates = _fetch_metadata_candidates(Code, query, max_results=max_results, source=source)
    fetch_sec = time.perf_counter() - t0

    # 2. Rank in-memory with FTS5 BM25 over (title weight=3.0, description weight=1.5, channel weight=0.5)
    t1 = time.perf_counter()
    fts_query = Code._build_fts5_or_query(query)
    results = []

    if candidates and fts_query:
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
                [(c["title"], c["description"], c["channel"], c["id"]) for c in candidates],
            )
            rows = conn.execute(
                """
                SELECT
                    video_id,
                    -bm25(meta_fts, 3.0, 1.5, 0.5) AS bm25_score,
                    snippet(meta_fts, 1, '[', ']', '...', 16) AS desc_snip
                FROM meta_fts
                WHERE meta_fts MATCH ?
                ORDER BY bm25(meta_fts, 3.0, 1.5, 0.5) ASC
                """,
                (fts_query,),
            ).fetchall()

        by_id = {c["id"]: c for c in candidates}
        raw_hits = []
        for r in rows:
            meta = by_id[r["video_id"]]
            raw_hits.append(
                {
                    "video_id": r["video_id"],
                    "title": meta["title"],
                    "views": meta["views"],
                    "timestamp": meta["upload_date"],
                    "start_sec": 0.0,
                    "end_sec": 0.0,
                    "bm25_score": r["bm25_score"],
                    "matched_snippet": r["desc_snip"] or meta["description"],
                }
            )

        blended = Code.score_blend_results(raw_hits)
        results = [
            {
                "video_id": h["video_id"],
                "title": h["title"],
                "views": h["views"],
                "start_sec": 0,
                "score": h["blend_score"],
                "bm25_score": h["bm25_score"],
                "snippet": re.sub(r"\s+", " ", (h.get("matched_snippet") or "")).strip(),
            }
            for h in blended
        ]

    rank_sec = time.perf_counter() - t1
    return {
        "pipeline": "Pipeline A: Title + Description Only (BM25, Zero Transcripts)",
        "query": query,
        "candidates": len(candidates),
        "fetch_sec": fetch_sec,
        "rank_sec": rank_sec,
        "total_sec": time.perf_counter() - t_total,
        "extra": f"metadata_source={source}, transcripts_fetched=0",
        "results": results,
    }


if __name__ == "__main__":
    parser = build_arg_parser("Pipeline A: Title + Description BM25 baseline")
    parser.add_argument("--source", choices=["auto", "ytdlp", "invidious"], default="auto")
    args = parser.parse_args()
    out = run_pipeline(args.query, max_results=args.max_results, source=args.source)
    print_report(out, top_k=args.top_k, as_json=args.json)
