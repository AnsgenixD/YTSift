"""Pipeline B — Transcript BM25 + Recency/Views Blended via Reciprocal Rank Fusion (RRF).

Why RRF instead of magic fixed caps (`bm25_cap=10`):
- Raw BM25 numbers drift depending on query length and how many videos are in your SQLite DB.
- Reciprocal Rank Fusion ignores raw score scales and merges two independent ranked lists
  purely by rank position (1st, 2nd, 3rd...):

      RRF(v) = w_bm25 / (k + rank_bm25(v))  +  w_meta / (k + rank_meta(v))

  where `k = 60` is the standard IR smoothing constant, and `rank_meta` orders videos by
  traction-gated views/day + recency (so low-view AI slop ranks near the bottom of `rank_meta`).
"""
from __future__ import annotations

import math
import time

from _shared import build_arg_parser, ensure_fetched_videos, load_core, print_report


def _metadata_quality_score(video: dict, now_ts: float, view_prior: float = 2500.0, tau_days: float = 365.0) -> float:
    """Pipeline 5 style metadata score: traction-weighted log(views/day) + recency."""
    views = max(0, int(video.get("views") or 0))
    ts = video.get("upload_date") or video.get("timestamp")
    view_conf = views / (views + view_prior) if view_prior > 0 else 1.0

    if ts:
        age_days = max(1.0, (now_ts - float(ts)) / 86400.0)
        vpd = views / age_days
        recency = math.exp(-age_days / max(1.0, tau_days))
    else:
        vpd = views / 365.0
        recency = 0.3

    # Multiply both velocity and recency by view_conf so "brand new + 20 views" ranks low
    return view_conf * (0.65 * math.log1p(vpd) + 0.35 * recency * 5.0)


def run_pipeline(
    query: str,
    max_results: int = 15,
    rrf_k: int = 60,
    w_bm25: float = 0.65,
    w_meta: float = 0.35,
) -> dict:
    Code = load_core()
    t_total = time.perf_counter()

    # 1. Fetch/cache transcripts
    t0 = time.perf_counter()
    videos = ensure_fetched_videos(query, max_results=max_results)
    fetch_sec = time.perf_counter() - t0

    # 2. Compute Ranking 1 (Transcript BM25) and Ranking 2 (Metadata Recency + Views/day), merge via RRF
    t1 = time.perf_counter()
    vids = [v["id"] for v in videos]
    raw_chunks = Code.search_transcript_chunks(query, limit=250, video_ids=vids)
    bm25_hits = Code.group_chunks_by_video(raw_chunks)
    bm25_hits.sort(key=lambda x: x["bm25_score"], reverse=True)

    bm25_rank = {h["video_id"]: idx for idx, h in enumerate(bm25_hits, start=1)}
    bm25_by_id = {h["video_id"]: h for h in bm25_hits}

    now_ts = time.time()
    # Only rank videos that actually matched at least one query token in their transcript
    matched_videos = [v for v in videos if v["id"] in bm25_by_id]
    matched_videos.sort(key=lambda v: _metadata_quality_score(v, now_ts), reverse=True)
    meta_rank = {v["id"]: idx for idx, v in enumerate(matched_videos, start=1)}

    fused = []
    for v in matched_videos:
        vid = v["id"]
        hit = bm25_by_id[vid]
        r_bm25 = bm25_rank[vid]
        r_meta = meta_rank[vid]
        rrf_score = (w_bm25 / (rrf_k + r_bm25)) + (w_meta / (rrf_k + r_meta))
        # Normalize so top possible score (rank 1 in both) == 1.0 for easy reading
        max_possible = (w_bm25 / (rrf_k + 1)) + (w_meta / (rrf_k + 1))
        fused.append(
            {
                "video_id": vid,
                "title": hit["title"],
                "views": hit["views"],
                "start_sec": hit["start_sec"],
                "end_sec": hit["end_sec"],
                "score": rrf_score / max_possible,
                "bm25_rank": r_bm25,
                "meta_rank": r_meta,
                "bm25_score": hit["bm25_score"],
                "snippet": f"[bm25#{r_bm25}, meta#{r_meta}] {hit['matched_snippet']}",
            }
        )

    fused.sort(key=lambda x: x["score"], reverse=True)
    rank_sec = time.perf_counter() - t1

    return {
        "pipeline": "Pipeline B: Transcript BM25 + Recency/Views (Reciprocal Rank Fusion)",
        "query": query,
        "candidates": len(videos),
        "fetch_sec": fetch_sec,
        "rank_sec": rank_sec,
        "total_sec": time.perf_counter() - t_total,
        "extra": f"rrf_k={rrf_k}, weights=({w_bm25:.2f} bm25, {w_meta:.2f} meta)",
        "results": fused,
    }


if __name__ == "__main__":
    parser = build_arg_parser("Pipeline B: BM25 + Metadata RRF Blend")
    args = parser.parse_args()
    out = run_pipeline(args.query, max_results=args.max_results)
    print_report(out, top_k=args.top_k, as_json=args.json)
