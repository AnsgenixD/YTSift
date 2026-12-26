"""Thin orchestrator for `ytsift`.

Read this file top-to-bottom to understand the whole pipeline:
1. `fetch.py`    — Search (Invidious -> yt-dlp) + concurrent paced caption fetch + circuit breaker
2. `cache.py`    — SQLite + FTS5 overlapping full-video chunk cache
3. `rank.py`     — BM25 + traction blend / RRF + spoken-language filter + optional reranker
4. `fallback.py` — Clean Title/Description/Chapter BM25 fallback when captions are blocked
"""
from __future__ import annotations

import asyncio
import re
import time

from .cache import (
    DB_PATH,
    get_cached_transcript,
    get_context_window,
    has_indexed_chunks,
    index_transcript_chunks,
    init_db,
    save_cached_transcript,
    update_video_metadata,
)
from .fallback import (
    clean_description_excerpt as _clean_description_excerpt,
    find_best_chapter as _find_best_chapter,
    rank_metadata_fallback as _rank_metadata_fallback,
)
from .fetch import (
    INVIDIOUS_BASE,
    check_invidious_is_up,
    fetch_candidates,
    fetch_one,
    fetch_transcript_api,
    is_in_cooldown,
    log as _log,
    search_with_invidious,
    search_with_ytdlp,
    set_cooldown,
)
from .rank import (
    _build_fts5_or_query,
    apply_optional_reranker as _apply_optional_reranker,
    build_fts5_or_query,
    group_chunks_by_video,
    looks_non_english_spoken as _looks_non_english_spoken,
    rank_videos,
    score_blend_results,
    score_rrf_results,
    search_transcript_chunks,
    select_distinct_moments,
)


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
    inv_up = check_invidious_is_up()
    search_source = "yt-dlp"
    if inv_up:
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

    # 2. Concurrent streaming fetch with pacing, cooldown & circuit breaker
    t_fetch0 = time.perf_counter()
    in_cd = is_in_cooldown()
    if in_cd:
        _log("Recent IpBlocked cooldown active; using cache + Invidious/metadata fallback.", quiet=quiet)

    sem = asyncio.Semaphore(max_concurrency)
    tasks = [
        asyncio.create_task(
            fetch_one(
                v,
                sem,
                fetch_timeout=fetch_timeout,
                db_path=db_path,
                quiet=quiet,
                invidious_up=inv_up,
                skip_live_youtube=in_cd,
            )
        )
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
                    circuit_broken = True
                    set_cooldown()
                    _log("Circuit breaker tripped (IpBlocked); routing remaining videos to fallback.", quiet=quiet)
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                            cancelled_early += 1
                    break
            elif status == "fetched":
                consecutive_blocks = 0

            if early_exit_hits and v.get("transcript"):
                partial_chunks = search_transcript_chunks(
                    query, limit=100, db_path=db_path, lang=lang, video_ids=[x["id"] for x in arrived]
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

    if circuit_broken:
        for v in videos:
            if v.get("fetch_status") == "cancelled_early":
                v["fetch_status"] = "transient:IpBlocked"
    fetch_sec = time.perf_counter() - t_fetch0

    # 3. Rank indexed transcript chunks
    t_rank0 = time.perf_counter()
    video_by_id = {v["id"]: v for v in videos}
    target_ids = [v["id"] for v in videos] if scope_to_search else None
    raw_chunks = search_transcript_chunks(query, limit=300, db_path=db_path, lang=lang, video_ids=target_ids)
    distinct = select_distinct_moments(raw_chunks, max_per_video=max(1, moments_per_video))
    for item in distinct:
        item["match_source"] = "transcript"

    if lang == "en":
        distinct = [
            item for item in distinct
            if not _looks_non_english_spoken(
                item.get("title") or "",
                (video_by_id.get(item["video_id"]) or {}).get("description") or "",
                (video_by_id.get(item["video_id"]) or {}).get("channel") or "",
            )
        ]
    if min_views > 0:
        distinct = [item for item in distinct if (item.get("views") or 0) >= min_views]

    ranked = score_rrf_results(distinct) if (use_rrf and moments_per_video == 1) else score_blend_results(distinct)

    # 4. Metadata BM25 fallback for transiently blocked videos
    transient_blocked = [v for v in videos if str(v.get("fetch_status", "")).startswith("transient:")]
    if transient_blocked and len(ranked) < top_k:
        fb_pool = transient_blocked
        if lang == "en":
            fb_pool = [
                v for v in fb_pool
                if not _looks_non_english_spoken(v.get("title") or "", v.get("description") or "", v.get("channel") or "")
            ]
        if min_views > 0:
            fb_pool = [v for v in fb_pool if (v.get("views") or 0) >= min_views]
        if fb_pool:
            _log(f"Applying metadata BM25 fallback for {len(fb_pool)} transiently blocked video(s)...", quiet=quiet)
            already_ids = {r["video_id"] for r in ranked}
            ranked.extend(f for f in _rank_metadata_fallback(query, fb_pool) if f["video_id"] not in already_ids)
            ranked.sort(key=lambda x: x["blend_score"], reverse=True)

    # 5. Build ~180s AI/human payload excerpts around best hit timestamps
    enriched = []
    for h in ranked[: max(top_k, 6 if use_rerank else top_k)]:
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

    return {
        "query": query,
        "search_source": search_source,
        "candidates_searched": len(videos),
        "transient_blocked_count": len(transient_blocked),
        "cancelled_early_count": cancelled_early,
        "timings_sec": {
            "search": round(search_sec, 3),
            "fetch": round(fetch_sec, 3),
            "rank": round(time.perf_counter() - t_rank0, 4),
            "total": round(time.perf_counter() - t_total0, 3),
        },
        "results": enriched[:top_k],
    }


def search_and_rank(**kwargs) -> dict:
    """Synchronous entry point wrapping `_search_and_rank_async`."""
    return asyncio.run(_search_and_rank_async(**kwargs))
