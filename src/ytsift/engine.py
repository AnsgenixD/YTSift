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
    get_cached_non_english_skip,
    get_cached_transcript,
    get_context_window,
    has_indexed_chunks,
    index_transcript_chunks,
    init_db,
    list_pending_queries,
    load_query_candidates_state,
    save_cached_transcript,
    save_query_candidates_state,
    update_video_metadata,
)
from .events import log_event
from .fallback import (
    clean_description_excerpt as _clean_description_excerpt,
    find_best_chapter as _find_best_chapter,
    rank_metadata_fallback as _rank_metadata_fallback,
)
from .fetch import (
    DEFAULT_FETCH_GAP_MAX,
    DEFAULT_FETCH_GAP_MIN,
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
    query_tokens as _query_tokens,
    rank_videos,
    score_blend_results,
    score_rrf_results,
    search_transcript_chunks,
    select_distinct_moments,
)


async def _search_and_rank_async(
    query: str = "",
    max_results: int = 12,
    top_k: int = 5,
    max_concurrency: int = 1,
    fetch_timeout: float = 6.0,
    fetch_gap_min: float = DEFAULT_FETCH_GAP_MIN,
    fetch_gap_max: float = DEFAULT_FETCH_GAP_MAX,
    fetch_all: bool = False,
    resume: bool = False,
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
    pacing_file=None,
    live_lock_file=None,
    cooldown_file=None,
    log_path=None,
) -> dict:
    from .fetch import _COOLDOWN_FILE, _LIVE_LOCK_FILE, _PACING_FILE

    eff_pacing = _PACING_FILE if pacing_file is None else pacing_file
    eff_lock = _LIVE_LOCK_FILE if live_lock_file is None else live_lock_file
    eff_cooldown = _COOLDOWN_FILE if cooldown_file is None else cooldown_file

    init_db(db_path)
    t_total0 = time.perf_counter()

    # 1. Search candidate videos (or load saved pending candidates on `--resume`)
    t_search0 = time.perf_counter()
    inv_up = False
    search_source = "resume_queue"
    search_blocked_by_cooldown = False
    videos: list[dict] = []

    if resume:
        resumed_q, saved_done, saved_pending, saved_lang, saved_min_views = load_query_candidates_state(
            query or None, db_path=db_path
        )
        if resumed_q is None:
            log_event(step="resume", status="empty", detail=f"query={query!r}", log_path=log_path)
            _log("No pending candidates saved to resume.", quiet=quiet)
            return {
                "query": query,
                "search_source": "resume_queue",
                "candidates_searched": 0,
                "transient_blocked_count": 0,
                "cancelled_early_count": 0,
                "pending_count": 0,
                "provisional": False,
                "ranking_status": "complete",
                "timings_sec": {"search": 0.0, "fetch": 0.0, "rank": 0.0, "total": 0.0},
                "results": [],
            }
        query = resumed_q
        lang = saved_lang
        min_views = max(min_views, saved_min_views)
        videos = saved_done + saved_pending
        fetch_all = True  # Resuming always processes all remaining saved pending items
        inv_up = check_invidious_is_up()
        log_event(
            step="resume",
            status="ok",
            detail=f"query={query!r} done={len(saved_done)} pending={len(saved_pending)}",
            log_path=log_path,
        )
        _log(
            f"Resuming {query!r}: {len(saved_done)} already resolved, {len(saved_pending)} pending.",
            quiet=quiet,
        )
    else:
        cd_before_search = is_in_cooldown(cooldown_file=eff_cooldown)
        inv_up = check_invidious_is_up()
        search_source = "yt-dlp"
        if inv_up:
            try:
                videos = search_with_invidious(query, max_results=max_results)
                search_source = "invidious"
                log_event(
                    step="invidious_search",
                    status="ok",
                    elapsed_ms=(time.perf_counter() - t_search0) * 1000.0,
                    detail=f"query={query!r} candidates={len(videos)}",
                    log_path=log_path,
                )
            except Exception as exc:
                log_event(
                    step="invidious_search",
                    status="error",
                    error=exc,
                    elapsed_ms=(time.perf_counter() - t_search0) * 1000.0,
                    detail=f"query={query!r}",
                    log_path=log_path,
                )
                if cd_before_search or is_in_cooldown(cooldown_file=eff_cooldown):
                    search_source = "cooldown_skipped_ytdlp"
                    search_blocked_by_cooldown = True
                    log_event(
                        step="ytdlp_search",
                        status="skipped_cooldown",
                        error="Active cooldown; skipped fallback yt-dlp search",
                        detail=f"query={query!r}",
                        log_path=log_path,
                    )
                    _log(
                        f"Invidious search failed ({type(exc).__name__}); skipping fallback yt-dlp search during active cooldown.",
                        quiet=quiet,
                    )
                else:
                    _log(f"Invidious search failed ({type(exc).__name__}); falling back to yt-dlp...", quiet=quiet)
                    t_yt0 = time.perf_counter()
                    try:
                        videos = search_with_ytdlp(query, max_results=max_results)
                        log_event(
                            step="ytdlp_search",
                            status="ok",
                            elapsed_ms=(time.perf_counter() - t_yt0) * 1000.0,
                            detail=f"query={query!r} candidates={len(videos)}",
                            log_path=log_path,
                        )
                    except Exception as yt_exc:
                        log_event(
                            step="ytdlp_search",
                            status="error",
                            error=yt_exc,
                            elapsed_ms=(time.perf_counter() - t_yt0) * 1000.0,
                            detail=f"query={query!r}",
                            log_path=log_path,
                        )
                        raise
        elif cd_before_search:
            search_source = "cooldown_skipped_ytdlp"
            search_blocked_by_cooldown = True
            log_event(
                step="ytdlp_search",
                status="skipped_cooldown",
                error="Active cooldown; skipped fallback yt-dlp search",
                detail=f"query={query!r}",
                log_path=log_path,
            )
            _log("Invidious offline during active cooldown; skipping fallback yt-dlp search.", quiet=quiet)
        else:
            _log("Invidious offline; using yt-dlp search...", quiet=quiet)
            try:
                videos = search_with_ytdlp(query, max_results=max_results)
                log_event(
                    step="ytdlp_search",
                    status="ok",
                    elapsed_ms=(time.perf_counter() - t_search0) * 1000.0,
                    detail=f"query={query!r} candidates={len(videos)}",
                    log_path=log_path,
                )
            except Exception as yt_exc:
                log_event(
                    step="ytdlp_search",
                    status="error",
                    error=yt_exc,
                    elapsed_ms=(time.perf_counter() - t_search0) * 1000.0,
                    detail=f"query={query!r}",
                    log_path=log_path,
                )
                raise
    search_sec = time.perf_counter() - t_search0
    _log(f"Search ({search_source}) took {search_sec:.2f}s ({len(videos)} candidates)", quiet=quiet)

    # 2. Pre-rank & optionally budget live caption fetches (`--fetch-all` fetches all eligible candidates)
    q_tokens = _query_tokens(query)
    cached_queue: list[dict] = []
    uncached_scored: list[tuple[float, dict]] = []
    skipped_prefilter = 0

    for v in videos:
        if lang == "en" and _looks_non_english_spoken(
            v.get("title") or "", v.get("description") or "", v.get("channel") or "", query=query
        ):
            v["transcript"] = []
            v["lang"] = "non_en"
            v["fetch_status"] = "skipped:non_en_title"
            skipped_prefilter += 1
            continue
        if min_views > 0 and (v.get("views") or 0) < min_views:
            v["transcript"] = []
            v["lang"] = "none"
            v["fetch_status"] = "skipped:min_views"
            skipped_prefilter += 1
            continue
        if get_cached_transcript(v["id"], db_path=db_path) is not None:
            cached_queue.append(v)
        elif lang == "en" and (cached_skip_lang := get_cached_non_english_skip(v["id"], db_path=db_path)) is not None:
            v["transcript"] = []
            v["lang"] = cached_skip_lang
            v["fetch_status"] = "cached:non_en_skip"
            log_event(
                step="non_en_skip_cache",
                status="skipped",
                video_id=v["id"],
                detail=f"lang={cached_skip_lang}",
                log_path=log_path,
            )
            skipped_prefilter += 1
            continue
        else:
            title_l = (v.get("title") or "").lower()
            t_cov = sum(1 for t in q_tokens if t in title_l) / max(1, len(q_tokens))
            views = max(0, int(v.get("views") or 0))
            v_conf = views / (views + 2500.0)
            uncached_scored.append((0.65 * t_cov + 0.35 * v_conf, v))

    uncached_scored.sort(key=lambda pair: pair[0], reverse=True)
    if fetch_all:
        selected_uncached = [v for _, v in uncached_scored]
        budget_deferred: list[dict] = []
    else:
        live_budget = max(top_k + 2, 5)
        selected_uncached = [v for _, v in uncached_scored[:live_budget]]
        budget_deferred = [v for _, v in uncached_scored[live_budget:]]
        for v in budget_deferred:
            v["transcript"] = []
            v["lang"] = "none"
            v["fetch_status"] = "skipped:fetch_budget"
            skipped_prefilter += 1

    fetch_queue = cached_queue + selected_uncached

    if skipped_prefilter:
        _log(
            f"Pre-ranked candidates: {len(cached_queue)} cached, {len(selected_uncached)} live queue, "
            f"{skipped_prefilter} skipped/deferred.",
            quiet=quiet,
        )

    # 3. Serialized live fetch (1 at a time) with uncapped gap, adaptive cooldown & circuit breaker
    t_fetch0 = time.perf_counter()
    in_cd = is_in_cooldown(cooldown_file=eff_cooldown)
    if in_cd:
        _log("Adaptive IpBlocked cooldown active; using cache + metadata fallback.", quiet=quiet)

    _RESOLVED_STATUSES = {
        "cached",
        "fetched",
        "fetched:invidious",
        "no_captions",
        "skipped:non_en_track",
        "cached:non_en_skip",
    }

    def _partition_state() -> tuple[list[dict], list[dict]]:
        done_list: list[dict] = []
        pending_list: list[dict] = []
        for item in videos:
            st = str(item.get("fetch_status") or "")
            if st in ("skipped:non_en_title", "skipped:min_views"):
                continue
            if st in _RESOLVED_STATUSES:
                done_list.append(item)
            else:
                pending_list.append(item)
        return done_list, pending_list

    def _persist_candidates_state() -> tuple[list[dict], list[dict]]:
        done_list, pending_list = _partition_state()
        if videos:
            save_query_candidates_state(
                query,
                done_videos=done_list,
                pending_videos=pending_list,
                lang=lang,
                min_views=min_views,
                db_path=db_path,
            )
        return done_list, pending_list

    sem = asyncio.Semaphore(1)
    inv_cap_state: dict = {"broken": False}
    english_only = lang == "en"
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
                english_only=english_only,
                invidious_cap_state=inv_cap_state,
                fetch_gap_min=fetch_gap_min,
                fetch_gap_max=fetch_gap_max,
                pacing_file=eff_pacing,
                live_lock_file=eff_lock,
                cooldown_file=eff_cooldown,
                log_path=log_path,
            )
        )
        for v in fetch_queue
    ]

    arrived: list[dict] = []
    confident_ids: set[str] = set()
    cancelled_early = 0
    circuit_broken = False
    breaker_status = "transient:IpBlocked"
    interrupted = False

    try:
        for coro in asyncio.as_completed(tasks):
            try:
                v = await coro
            except asyncio.CancelledError:
                cur_task = asyncio.current_task()
                if cur_task is not None and cur_task.cancelling():
                    raise
                continue
            arrived.append(v)

            status = str(v.get("fetch_status", ""))
            # Save incremental checkpoint after each live resolution so interrupts preserve progress
            if status in ("fetched", "no_captions", "skipped:non_en_track"):
                _persist_candidates_state()

            # Stop ALL live fetching immediately on the FIRST IpBlocked or RequestBlocked
            if status in ("transient:IpBlocked", "transient:RequestBlocked"):
                if not circuit_broken:
                    circuit_broken = True
                    breaker_status = status
                    cd_sec = v.get("cooldown_sec")
                    if cd_sec is None:
                        cd_sec = set_cooldown(cooldown_file=eff_cooldown)
                    log_event(
                        step="circuit_breaker",
                        status=status,
                        video_id=v["id"],
                        error=f"Stopped all live fetching on first block; cooldown={int(cd_sec)}s",
                        log_path=log_path,
                    )
                    _log(
                        f"Circuit breaker tripped on first {status.split(':', 1)[-1]}; "
                        f"{int(cd_sec // 60)}m cooldown set, stopping live fetches.",
                        quiet=quiet,
                    )
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                            cancelled_early += 1
                    break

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
    except asyncio.CancelledError:
        interrupted = True
        log_event(
            step="interrupted",
            status="cancelled",
            detail=f"query={query!r} arrived={len(arrived)}",
            log_path=log_path,
        )
        raise
    finally:
        # Cancel any still-running tasks and WAIT for every worker thread to exit & release its lock
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        # Mark cancelled or unstarted queued tasks as transient when circuit breaker tripped
        if circuit_broken:
            for v in fetch_queue:
                if v.get("fetch_status") in (None, "cancelled_early"):
                    v["fetch_status"] = breaker_status

        # Always persist finished + pending state, even when interrupted (Ctrl+C / CancelledError)
        done_for_save, pending_for_save = _persist_candidates_state()
        if interrupted:
            log_event(
                step="interrupt_saved",
                status="saved",
                detail=f"query={query!r} done={len(done_for_save)} pending={len(pending_for_save)}",
                log_path=log_path,
            )

    fetch_sec = time.perf_counter() - t_fetch0

    # 4. Rank indexed transcript chunks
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
                query=query,
            )
        ]
    if min_views > 0:
        distinct = [item for item in distinct if (item.get("views") or 0) >= min_views]

    ranked = score_rrf_results(distinct) if (use_rrf and moments_per_video == 1) else score_blend_results(distinct)

    # 5. Metadata BM25 fallback for transiently blocked videos
    transient_blocked = [v for v in videos if str(v.get("fetch_status", "")).startswith("transient:")]
    if transient_blocked and len(ranked) < top_k:
        fb_pool = transient_blocked
        if lang == "en":
            fb_pool = [
                v for v in fb_pool
                if not _looks_non_english_spoken(
                    v.get("title") or "", v.get("description") or "", v.get("channel") or "", query=query
                )
            ]
        if min_views > 0:
            fb_pool = [v for v in fb_pool if (v.get("views") or 0) >= min_views]
        if fb_pool:
            _log(f"Applying metadata BM25 fallback for {len(fb_pool)} transiently blocked video(s)...", quiet=quiet)
            already_ids = {r["video_id"] for r in ranked}
            blocked_or_cd = (
                in_cd
                or circuit_broken
                or is_in_cooldown(cooldown_file=eff_cooldown)
                or any(
                    str(v.get("fetch_status", "")) in ("transient:IpBlocked", "transient:RequestBlocked", "transient:Cooldown")
                    for v in fb_pool
                )
            )
            ranked.extend(
                f for f in _rank_metadata_fallback(
                    query,
                    fb_pool,
                    db_path=db_path,
                    allow_ytdlp_enrich=not blocked_or_cd,
                    cooldown_file=eff_cooldown,
                    log_path=log_path,
                )
                if f["video_id"] not in already_ids
            )
            log_event(
                step="metadata_fallback",
                status="ok",
                detail=f"videos={len(fb_pool)} blocked_or_cd={blocked_or_cd}",
                log_path=log_path,
            )
            ranked.sort(key=lambda x: x["blend_score"], reverse=True)

    # 6. Build ~180s AI/human payload excerpts around best hit timestamps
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
            excerpt = (
                h.get("clean_excerpt")
                or _clean_description_excerpt(meta.get("description") or "", h.get("matched_snippet") or "", q_tokens=q_tokens)
            ).strip()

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

    final_results = enriched[:top_k]
    is_provisional = (
        search_blocked_by_cooldown
        or bool(pending_for_save)
        or any(r.get("match_source") == "metadata_fallback" for r in final_results)
    )
    total_sec = time.perf_counter() - t_total0
    log_event(
        step="query_done",
        status="provisional" if is_provisional else "complete",
        elapsed_ms=total_sec * 1000.0,
        detail=f"query={query!r} results={len(final_results)} pending={len(pending_for_save)} blocked={len(transient_blocked)}",
        log_path=log_path,
    )

    return {
        "query": query,
        "search_source": search_source,
        "candidates_searched": len(videos),
        "transient_blocked_count": len(transient_blocked),
        "cancelled_early_count": cancelled_early,
        "pending_count": len(pending_for_save),
        "provisional": is_provisional,
        "ranking_status": "provisional" if is_provisional else "complete",
        "timings_sec": {
            "search": round(search_sec, 3),
            "fetch": round(fetch_sec, 3),
            "rank": round(time.perf_counter() - t_rank0, 4),
            "total": round(total_sec, 3),
        },
        "results": final_results,
    }


def search_and_rank(**kwargs) -> dict:
    """Synchronous entry point wrapping `_search_and_rank_async`."""
    return asyncio.run(_search_and_rank_async(**kwargs))


async def _resume_all_pending_async(
    top_k: int = 5,
    fetch_timeout: float = 6.0,
    fetch_gap_min: float = DEFAULT_FETCH_GAP_MIN,
    fetch_gap_max: float = DEFAULT_FETCH_GAP_MAX,
    window_sec: float | None = 180.0,
    max_excerpt_chars: int = 1800,
    scope_to_search: bool = True,
    min_views: int = 0,
    use_rrf: bool = False,
    moments_per_video: int = 1,
    use_rerank: bool = False,
    db_path: str = DB_PATH,
    quiet: bool = False,
    pacing_file=None,
    live_lock_file=None,
    cooldown_file=None,
    log_path=None,
) -> dict:
    from .fetch import _COOLDOWN_FILE

    eff_cooldown = _COOLDOWN_FILE if cooldown_file is None else cooldown_file
    init_db(db_path)
    t0 = time.perf_counter()
    pending_queries = list_pending_queries(db_path=db_path)
    if not pending_queries:
        log_event(step="resume_all", status="empty", log_path=log_path)
        _log("No pending queries saved to resume.", quiet=quiet)
        return {
            "mode": "resume_all",
            "queries_attempted": 0,
            "queries_completed": 0,
            "stopped_by_cooldown": False,
            "remaining_pending_queries": [],
            "provisional": False,
            "ranking_status": "complete",
            "runs": [],
        }

    runs: list[dict] = []
    stopped_by_cooldown = False
    for entry in pending_queries:
        if is_in_cooldown(cooldown_file=eff_cooldown):
            stopped_by_cooldown = True
            _log("Cooldown active; pausing --resume-all before next pending query.", quiet=quiet)
            break
        res = await _search_and_rank_async(
            query=entry["query"],
            top_k=top_k,
            max_concurrency=1,
            fetch_timeout=fetch_timeout,
            fetch_gap_min=fetch_gap_min,
            fetch_gap_max=fetch_gap_max,
            fetch_all=True,
            resume=True,
            window_sec=window_sec,
            max_excerpt_chars=max_excerpt_chars,
            scope_to_search=scope_to_search,
            min_views=min_views,
            use_rrf=use_rrf,
            moments_per_video=moments_per_video,
            use_rerank=use_rerank,
            db_path=db_path,
            quiet=quiet,
            pacing_file=pacing_file,
            live_lock_file=live_lock_file,
            cooldown_file=eff_cooldown,
            log_path=log_path,
        )
        runs.append(res)
        if is_in_cooldown(cooldown_file=eff_cooldown):
            stopped_by_cooldown = True
            _log("Cooldown triggered during --resume-all; stopping remaining queries.", quiet=quiet)
            break

    remaining = list_pending_queries(db_path=db_path)
    is_prov = bool(remaining) or any(r.get("provisional") for r in runs)
    log_event(
        step="resume_all",
        status="provisional" if is_prov else "complete",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"attempted={len(runs)} remaining={len(remaining)} stopped_by_cooldown={stopped_by_cooldown}",
        log_path=log_path,
    )
    return {
        "mode": "resume_all",
        "queries_attempted": len(runs),
        "queries_completed": sum(1 for r in runs if not r.get("provisional")),
        "stopped_by_cooldown": stopped_by_cooldown,
        "remaining_pending_queries": remaining,
        "provisional": is_prov,
        "ranking_status": "provisional" if is_prov else "complete",
        "runs": runs,
    }


def resume_all_pending(**kwargs) -> dict:
    """Synchronous entry point wrapping `_resume_all_pending_async`."""
    return asyncio.run(_resume_all_pending_async(**kwargs))
