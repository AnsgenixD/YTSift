"""Pipeline F — Concurrent Streaming Fetch + Early Exit (`asyncio.as_completed`).

Why this exists:
- When searching 20-30 videos cold, waiting for the slowest 3-4 stragglers can double latency.
- Pipeline F fires off fetches concurrently under a Semaphore, scores each video *immediately*
  as its transcript finishes arriving, and cancels remaining in-flight tasks the instant we
  have `target_hits` (default 5) high-confidence matches (`blend_score >= min_confidence` and
  `views >= min_views`).
"""
from __future__ import annotations

import asyncio
import time

from _shared import build_arg_parser, load_core, print_report


async def _run_streaming(
    Code,
    query: str,
    max_results: int = 20,
    max_concurrency: int = 5,
    target_hits: int = 5,
    min_confidence: float = 0.42,
    min_views: int = 1000,
) -> dict:
    Code.init_db()
    t_total = time.perf_counter()

    # 1. Search candidate list
    t_search0 = time.perf_counter()
    if Code.check_invidious_is_up():
        try:
            videos = Code.search_with_invidious(query, max_results)
        except Exception:
            videos = Code.search_with_ytdlp(query, max_results)
    else:
        videos = Code.search_with_ytdlp(query, max_results)
    search_sec = time.perf_counter() - t_search0

    # 2. Stream transcripts as they finish; rank each arrival immediately
    sem = asyncio.Semaphore(max_concurrency)
    tasks = [asyncio.create_task(Code.fetch_one(v, sem)) for v in videos]

    arrived_ids: list[str] = []
    confident_ids: set[str] = set()
    rank_accum_sec = 0.0
    cancelled_count = 0

    t_fetch0 = time.perf_counter()
    try:
        for coro in asyncio.as_completed(tasks):
            video = await coro
            arrived_ids.append(video["id"])

            if not video.get("transcript") or not str(video.get("lang", "")).startswith("en"):
                continue

            t_r0 = time.perf_counter()
            ranked_so_far = Code.rank_videos(query, [v for v in videos if v["id"] in arrived_ids])
            rank_accum_sec += time.perf_counter() - t_r0

            for h in ranked_so_far:
                if h["blend_score"] >= min_confidence and (h.get("views") or 0) >= min_views:
                    confident_ids.add(h["video_id"])

            if len(confident_ids) >= target_hits:
                # Early exit! Cancel remaining pending tasks cleanly.
                for t in tasks:
                    if not t.done():
                        t.cancel()
                        cancelled_count += 1
                break
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)

    fetch_sec = search_sec + (time.perf_counter() - t_fetch0) - rank_accum_sec

    t_final0 = time.perf_counter()
    final_ranked = Code.rank_videos(query, [v for v in videos if v["id"] in arrived_ids])
    rank_sec = rank_accum_sec + (time.perf_counter() - t_final0)

    results = [
        {
            "video_id": h["video_id"],
            "title": h["title"],
            "views": h["views"],
            "start_sec": h["start_sec"],
            "score": h["blend_score"],
            "snippet": h["matched_snippet"],
        }
        for h in final_ranked
    ]

    return {
        "pipeline": "Pipeline F: Streaming Concurrent Fetch + Early Exit",
        "query": query,
        "candidates": len(videos),
        "fetch_sec": max(0.0, fetch_sec),
        "rank_sec": rank_sec,
        "total_sec": time.perf_counter() - t_total,
        "extra": (
            f"completed={len(arrived_ids)}/{len(videos)}, confident={len(confident_ids)}/{target_hits}, "
            f"cancelled_early={cancelled_count}"
        ),
        "results": results,
    }


def run_pipeline(
    query: str,
    max_results: int = 20,
    target_hits: int = 5,
    min_confidence: float = 0.42,
    min_views: int = 1000,
) -> dict:
    Code = load_core()
    return asyncio.run(
        _run_streaming(
            Code,
            query,
            max_results=max_results,
            target_hits=target_hits,
            min_confidence=min_confidence,
            min_views=min_views,
        )
    )


if __name__ == "__main__":
    parser = build_arg_parser("Pipeline F: Streaming fetch + early exit", default_max_results=20)
    parser.add_argument("--target-hits", type=int, default=5)
    parser.add_argument("--min-confidence", type=float, default=0.42)
    parser.add_argument("--min-views", type=int, default=1000)
    args = parser.parse_args()
    out = run_pipeline(
        args.query,
        max_results=args.max_results,
        target_hits=args.target_hits,
        min_confidence=args.min_confidence,
        min_views=args.min_views,
    )
    print_report(out, top_k=args.top_k, as_json=args.json)
