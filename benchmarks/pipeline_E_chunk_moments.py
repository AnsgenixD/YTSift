"""Pipeline E — Chunk-Level Timestamped Moment Ranking.

Why this exists:
- Instead of collapsing every video to 1 row right away, Pipeline E treats *timestamped
  teaching moments* (`?v=<id>&t=<start>s`) as first-class search results.
- Great when an hour-long university lecture has TWO distinct gold-standard 4-minute sections
  (e.g., page tables at 14:20 and TLB misses at 38:10).
- Prevents overlapping neighbor chunks from spamming the list by requiring at least
  `min_gap_sec` (default 90s) between hits from the same video and capping at `max_per_video=2`.
"""
from __future__ import annotations

import time

from _shared import build_arg_parser, ensure_fetched_videos, load_core, print_report


def select_distinct_moments(
    scored_chunks: list[dict],
    max_per_video: int = 2,
    min_gap_sec: float = 90.0,
) -> list[dict]:
    """Keep up to `max_per_video` non-overlapping moments per video (sorted by blend_score)."""
    chosen_by_vid: dict[str, list[dict]] = {}
    selected: list[dict] = []

    for ch in scored_chunks:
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


def run_pipeline(
    query: str,
    max_results: int = 15,
    max_per_video: int = 2,
    min_gap_sec: float = 90.0,
) -> dict:
    Code = load_core()
    t_total = time.perf_counter()

    # 1. Fetch/cache transcripts
    t0 = time.perf_counter()
    videos = ensure_fetched_videos(query, max_results=max_results)
    fetch_sec = time.perf_counter() - t0

    # 2. Score ALL matching chunks individually, then pick distinct timestamped moments
    t1 = time.perf_counter()
    raw_chunks = Code.search_transcript_chunks(
        query,
        limit=300,
        video_ids=[v["id"] for v in videos],
    )
    scored_chunks = Code.score_blend_results(raw_chunks)
    moments = select_distinct_moments(
        scored_chunks,
        max_per_video=max_per_video,
        min_gap_sec=min_gap_sec,
    )

    results = [
        {
            "video_id": m["video_id"],
            "title": m["title"],
            "views": m["views"],
            "start_sec": m["start_sec"],
            "end_sec": m["end_sec"],
            "score": m["blend_score"],
            "bm25_score": m["bm25_score"],
            "snippet": f"[{int(m['start_sec'])}s-{int(m['end_sec'])}s] {m['matched_snippet']}",
        }
        for m in moments
    ]
    rank_sec = time.perf_counter() - t1

    return {
        "pipeline": "Pipeline E: Chunk-Level Timestamped Moment Ranking",
        "query": query,
        "candidates": len(videos),
        "fetch_sec": fetch_sec,
        "rank_sec": rank_sec,
        "total_sec": time.perf_counter() - t_total,
        "extra": f"raw_chunk_hits={len(raw_chunks)}, max_per_video={max_per_video}, min_gap_sec={min_gap_sec}s",
        "results": results,
    }


if __name__ == "__main__":
    parser = build_arg_parser("Pipeline E: Timestamped moment ranking")
    parser.add_argument("--max-per-video", type=int, default=2)
    parser.add_argument("--min-gap-sec", type=float, default=90.0)
    args = parser.parse_args()
    out = run_pipeline(
        args.query,
        max_results=args.max_results,
        max_per_video=args.max_per_video,
        min_gap_sec=args.min_gap_sec,
    )
    print_report(out, top_k=args.top_k, as_json=args.json)
