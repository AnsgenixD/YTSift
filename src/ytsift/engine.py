"""Thin orchestrator for `ytsift`.

Read this file top-to-bottom to understand the whole pipeline:
1. `fetch.py`    — Search (Invidious -> yt-dlp) + serialized 1-at-a-time paced caption fetch + first-block cooldown
2. `cache.py`    — SQLite (WAL) + FTS5 full-video chunk cache + pending resume queue + teaching-anchored sampling
3. `rank.py`     — BM25 + traction blend / RRF + spoken-language & version-mismatch filters + optional reranker
4. `fallback.py` — Clean Title/Description/Chapter BM25 fallback when captions are blocked
5. `trusted.py`  — User-curated trusted-channels config (empty by default)
6. `events.py`   — Structured JSONL event logger (`~/.cache/ytsift/events.jsonl`)
"""
from __future__ import annotations

import asyncio
import random
import re
import time

from .cache import (
    DB_PATH,
    _format_timestamp,
    find_cached_trusted_videos,
    get_cached_non_english_skip,
    get_cached_transcript,
    get_context_window,
    get_transcript_samples,
    has_indexed_chunks,
    index_transcript_chunks,
    init_db,
    list_pending_queries,
    load_needs_search_meta,
    load_query_candidates_state,
    load_saved_query_phrasings,
    remove_pending_query,
    save_cached_transcript,
    save_needs_search_query,
    save_query_candidates_state,
    update_video_metadata,
)
from .events import log_event
from .trusted import (
    add_trusted_channel,
    is_trusted_channel,
    load_trusted_channels,
    remove_trusted_channel,
)
from .fallback import (
    clean_description_excerpt as _clean_description_excerpt,
    find_best_chapter as _find_best_chapter,
    rank_metadata_fallback as _rank_metadata_fallback,
)
from .fetch import (
    DEFAULT_FETCH_GAP_MAX,
    DEFAULT_FETCH_GAP_MIN,
    INVIDIOUS_BASE,
    _acquire_cross_process_live_lock_async,
    _release_cross_process_live_lock,
    check_invidious_is_up,
    fetch_candidates,
    fetch_one,
    fetch_transcript_api,
    is_in_cooldown,
    log as _log,
    read_last_fetch_timestamp,
    record_live_fetch_timestamp,
    search_with_invidious,
    search_with_ytdlp,
    set_cooldown,
)
from .rank import (
    _build_fts5_or_query,
    apply_optional_reranker as _apply_optional_reranker,
    build_fts5_or_query,
    group_chunks_by_video,
    is_version_mismatch,
    looks_non_english_spoken as _looks_non_english_spoken,
    passes_topic_relevance,
    query_tokens as _query_tokens,
    rank_videos,
    score_blend_results,
    score_rrf_results,
    search_transcript_chunks,
    select_distinct_moments,
    short_topic_query,
)


async def _search_and_rank_async(
    query: str = "",
    queries: list[str] | None = None,
    topic: str | None = None,
    max_results: int = 12,
    top_k: int = 5,
    max_concurrency: int = 1,
    fetch_timeout: float = 6.0,
    fetch_gap_min: float = DEFAULT_FETCH_GAP_MIN,
    fetch_gap_max: float = DEFAULT_FETCH_GAP_MAX,
    fetch_all: bool = False,
    queue_only: bool = False,
    cache_only: bool = False,
    resume: bool = False,
    early_exit_hits: int | None = None,
    window_sec: float | None = 180.0,
    sample_sec: float = 60.0,
    max_excerpt_chars: int = 3000,
    scope_to_search: bool = True,
    lang: str | None = "en",
    min_views: int = 0,
    use_rrf: bool = False,
    moments_per_video: int = 1,
    use_rerank: bool = False,
    trusted_channels: list[str] | None = None,
    trusted_file=None,
    requested_at: float | None = None,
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

    # Build deduplicated ordered list of search phrasings for this topic
    raw_qs = ([query] if (query or "").strip() else []) + list(queries or [])
    search_queries: list[str] = []
    seen_q_keys: set[str] = set()
    for q_item in raw_qs:
        clean_q = " ".join(str(q_item).split()).strip()
        if clean_q and clean_q.lower() not in seen_q_keys:
            seen_q_keys.add(clean_q.lower())
            search_queries.append(clean_q)
    query = search_queries[0] if search_queries else ""
    active_trusted = load_trusted_channels(trusted_file=trusted_file, extra=trusted_channels)

    # 1. Search candidate videos across phrasings & trusted channels (merging duplicates before fetching)
    t_search0 = time.perf_counter()
    inv_up = False
    search_source = "resume_queue"
    search_blocked_by_cooldown = False
    needs_search_saved = False
    raw_candidates_before_merge = 0
    videos: list[dict] = []
    run_live_search = not cache_only and not resume
    query_requested_at = time.time() if requested_at is None else float(requested_at)

    resuming_needs_search = False
    if cache_only:
        search_source = "cache_only"
        scope_to_search = False
        combined_query = " ".join(search_queries) if search_queries else query
        search_sec = 0.0
        fetch_sec = 0.0
        cancelled_early = 0
        circuit_broken = False
        in_cd = False
        pending_for_save: list[dict] = []
        q_tokens = _query_tokens(combined_query)
        log_event(
            step="cache_only",
            status="ok",
            detail=f"query={query!r} phrasings={len(search_queries)} lang={lang}",
            log_path=log_path,
        )
    elif resume:
        resumed_q, saved_done, saved_pending, saved_lang, saved_min_views = load_query_candidates_state(
            query or None, db_path=db_path
        )
        if resumed_q is None:
            log_event(step="resume", status="empty", detail=f"query={query!r}", log_path=log_path)
            _log("No pending candidates saved to resume.", quiet=quiet)
            return {
                "query": query,
                "queries": search_queries,
                "search_source": "resume_queue",
                "queue_only": queue_only,
                "cache_only": False,
                "needs_search": False,
                "candidates_searched": 0,
                "raw_candidates_before_merge": 0,
                "trusted_channels_configured": len(active_trusted),
                "transient_blocked_count": 0,
                "cancelled_early_count": 0,
                "pending_count": 0,
                "provisional": False,
                "ranking_status": "complete",
                "timings_sec": {"search": 0.0, "fetch": 0.0, "rank": 0.0, "total": 0.0},
                "results": [],
            }
        query = resumed_q
        saved_phrasings = load_saved_query_phrasings(resumed_q, db_path=db_path)
        merged_qs: list[str] = []
        seen_rq: set[str] = set()
        for q_item in [*saved_phrasings, *search_queries]:
            clean_rq = " ".join(str(q_item).split()).strip()
            if clean_rq and clean_rq.lower() not in seen_rq:
                seen_rq.add(clean_rq.lower())
                merged_qs.append(clean_rq)
        search_queries = merged_qs or [query]
        lang = saved_lang
        min_views = max(min_views, saved_min_views)
        fetch_all = True  # Resuming always processes all remaining saved pending items
        ns_meta = load_needs_search_meta(resumed_q, db_path=db_path)
        if ns_meta is not None:
            # Deferred query that got 0 search results during cooldown -> run search now!
            max_results = int(ns_meta.get("max_results") or max_results)
            if not topic and ns_meta.get("topic"):
                topic = ns_meta["topic"]
            if ns_meta.get("trusted_channels"):
                active_trusted = load_trusted_channels(
                    trusted_file=trusted_file,
                    extra=[*(trusted_channels or []), *ns_meta["trusted_channels"]],
                )
            if requested_at is None and ns_meta.get("requested_at"):
                query_requested_at = float(ns_meta["requested_at"])
            run_live_search = True
            resuming_needs_search = True
            log_event(
                step="resume",
                status="needs_search",
                detail=f"query={query!r} phrasings={len(search_queries)}",
                log_path=log_path,
            )
            _log(f"Resuming deferred search for {query!r} ({len(search_queries)} phrasing(s))...", quiet=quiet)
        else:
            videos = saved_done + saved_pending
            for v in videos:
                v["trusted_channel"] = is_trusted_channel(v.get("channel"), active_trusted)
            raw_candidates_before_merge = len(videos)
            inv_up = check_invidious_is_up()
            log_event(
                step="resume",
                status="ok",
                detail=f"query={query!r} phrasings={len(search_queries)} done={len(saved_done)} pending={len(saved_pending)}",
                log_path=log_path,
            )
            _log(
                f"Resuming {query!r}: {len(saved_done)} already resolved, {len(saved_pending)} pending.",
                quiet=quiet,
            )

    if run_live_search:
        resume_lock_fh = None
        if resuming_needs_search and not is_in_cooldown(cooldown_file=eff_cooldown):
            lo_gap = max(0.0, float(fetch_gap_min))
            hi_gap = max(lo_gap, float(fetch_gap_max))
            cur_last = read_last_fetch_timestamp(pacing_file) if pacing_file is not None else read_last_fetch_timestamp()
            if cur_last > 0.0:
                chosen_gap = random.uniform(lo_gap, hi_gap) if hi_gap > lo_gap else lo_gap
                wait_s = max(0.0, (cur_last + chosen_gap) - time.time())
                if wait_s > 0.0:
                    log_event(
                        step="pacing_wait",
                        status="waiting",
                        detail=f"resume_needs_search={query!r} wait_sec={wait_s:.2f}",
                        log_path=log_path,
                    )
                    await asyncio.sleep(wait_s)
            if not is_in_cooldown(cooldown_file=eff_cooldown):
                resume_lock_fh = (
                    await _acquire_cross_process_live_lock_async(live_lock_file)
                    if live_lock_file is not None
                    else await _acquire_cross_process_live_lock_async()
                )
        try:
            cd_before_search = is_in_cooldown(cooldown_file=eff_cooldown)
            inv_up = check_invidious_is_up()
            search_source = "invidious" if inv_up else "yt-dlp"
            merged_by_id: dict[str, dict] = {}

            def _merge_candidate(cand: dict, source_q: str, trusted_flag: bool) -> None:
                vid = cand.get("id")
                if not vid:
                    return
                existing = merged_by_id.get(vid)
                if existing is None:
                    item = dict(cand)
                    item["matched_queries"] = [source_q]
                    item["trusted_channel"] = trusted_flag
                    merged_by_id[vid] = item
                    return
                if source_q not in existing["matched_queries"]:
                    existing["matched_queries"].append(source_q)
                existing["trusted_channel"] = bool(existing.get("trusted_channel")) or trusted_flag
                for fld in ("title", "description", "channel", "duration", "upload_date"):
                    if not existing.get(fld) and cand.get(fld):
                        existing[fld] = cand[fld]
                if isinstance(cand.get("views"), int) and (
                    not isinstance(existing.get("views"), int) or cand["views"] > existing["views"]
                ):
                    existing["views"] = cand["views"]

            def _search_one_phrasing(q_str: str, limit: int) -> list[dict]:
                nonlocal search_source, search_blocked_by_cooldown
                t_q0 = time.perf_counter()
                if inv_up:
                    try:
                        found = search_with_invidious(q_str, max_results=limit)
                        search_source = "invidious"
                        log_event(
                            step="invidious_search",
                            status="ok",
                            elapsed_ms=(time.perf_counter() - t_q0) * 1000.0,
                            detail=f"query={q_str!r} candidates={len(found)}",
                            log_path=log_path,
                        )
                        return found
                    except Exception as exc:
                        log_event(
                            step="invidious_search",
                            status="error",
                            error=exc,
                            elapsed_ms=(time.perf_counter() - t_q0) * 1000.0,
                            detail=f"query={q_str!r}",
                            log_path=log_path,
                        )
                        if cd_before_search or is_in_cooldown(cooldown_file=eff_cooldown):
                            search_source = "cooldown_skipped_ytdlp"
                            search_blocked_by_cooldown = True
                            log_event(
                                step="ytdlp_search",
                                status="skipped_cooldown",
                                error="Active cooldown; skipped fallback yt-dlp search",
                                detail=f"query={q_str!r}",
                                log_path=log_path,
                            )
                            _log(
                                f"Invidious search failed ({type(exc).__name__}); skipping fallback yt-dlp search during active cooldown.",
                                quiet=quiet,
                            )
                            return []
                        _log(f"Invidious search failed ({type(exc).__name__}); falling back to yt-dlp...", quiet=quiet)
                        search_source = "yt-dlp"
                        t_yt0 = time.perf_counter()
                        try:
                            found = search_with_ytdlp(q_str, max_results=limit)
                            log_event(
                                step="ytdlp_search",
                                status="ok",
                                elapsed_ms=(time.perf_counter() - t_yt0) * 1000.0,
                                detail=f"query={q_str!r} candidates={len(found)}",
                                log_path=log_path,
                            )
                            return found
                        except Exception as yt_exc:
                            log_event(
                                step="ytdlp_search",
                                status="error",
                                error=yt_exc,
                                elapsed_ms=(time.perf_counter() - t_yt0) * 1000.0,
                                detail=f"query={q_str!r}",
                                log_path=log_path,
                            )
                            raise
                if cd_before_search or is_in_cooldown(cooldown_file=eff_cooldown):
                    search_source = "cooldown_skipped_ytdlp"
                    search_blocked_by_cooldown = True
                    log_event(
                        step="ytdlp_search",
                        status="skipped_cooldown",
                        error="Active cooldown; skipped fallback yt-dlp search",
                        detail=f"query={q_str!r}",
                        log_path=log_path,
                    )
                    _log("Invidious offline during active cooldown; skipping fallback yt-dlp search.", quiet=quiet)
                    return []
                _log("Invidious offline; using yt-dlp search...", quiet=quiet)
                try:
                    found = search_with_ytdlp(q_str, max_results=limit)
                    log_event(
                        step="ytdlp_search",
                        status="ok",
                        elapsed_ms=(time.perf_counter() - t_q0) * 1000.0,
                        detail=f"query={q_str!r} candidates={len(found)}",
                        log_path=log_path,
                    )
                    return found
                except Exception as yt_exc:
                    log_event(
                        step="ytdlp_search",
                        status="error",
                        error=yt_exc,
                        elapsed_ms=(time.perf_counter() - t_q0) * 1000.0,
                        detail=f"query={q_str!r}",
                        log_path=log_path,
                    )
                    raise

            for q_str in search_queries:
                found = _search_one_phrasing(q_str, max_results)
                raw_candidates_before_merge += len(found)
                for cand in found:
                    _merge_candidate(cand, q_str, is_trusted_channel(cand.get("channel"), active_trusted))

            combined_q_all = " ".join(search_queries) if search_queries else query
            topic_tokens_all = _query_tokens(combined_q_all)

            # Trusted-channel discovery: merge locally cached relevant hits + targeted search hits
            if active_trusted and combined_q_all:
                cached_trusted = find_cached_trusted_videos(
                    build_fts5_or_query(combined_q_all, expand_hindi=(lang != "en")),
                    active_trusted,
                    lang=lang,
                    db_path=db_path,
                    query=combined_q_all,
                )
                for ct in cached_trusted:
                    if is_version_mismatch(combined_q_all, ct.get("title") or ""):
                        continue
                    _merge_candidate(ct, f"trusted_cache:{ct.get('channel') or ''}", True)

                if not search_blocked_by_cooldown and query:
                    trusted_topic = (topic or "").strip() or short_topic_query(query)
                    for ch_name in active_trusted:
                        t_found = _search_one_phrasing(f"{trusted_topic} {ch_name}", min(5, max_results))
                        matched_cnt = 0
                        for cand in t_found:
                            if not is_trusted_channel(cand.get("channel"), [ch_name]):
                                continue
                            if is_version_mismatch(combined_q_all, cand.get("title") or "", description=cand.get("description") or ""):
                                continue
                            haystack = f"{cand.get('title') or ''} {cand.get('description') or ''}".lower()
                            if topic_tokens_all and not any(tok in haystack for tok in topic_tokens_all):
                                continue
                            raw_candidates_before_merge += 1
                            _merge_candidate(cand, f"trusted:{ch_name}", True)
                            matched_cnt += 1
                        log_event(
                            step="trusted_search",
                            status="ok",
                            detail=f"channel={ch_name!r} topic={trusted_topic!r} matched={matched_cnt}",
                            log_path=log_path,
                        )

            videos = list(merged_by_id.values())
            if len(search_queries) > 1 or active_trusted:
                log_event(
                    step="search_merge",
                    status="ok",
                    detail=(
                        f"phrasings={len(search_queries)} raw={raw_candidates_before_merge} "
                        f"unique={len(videos)} trusted={sum(1 for v in videos if v.get('trusted_channel'))}"
                    ),
                    log_path=log_path,
                )
        finally:
            if resume_lock_fh is not None:
                if pacing_file is not None:
                    record_live_fetch_timestamp(pacing_file=pacing_file)
                else:
                    record_live_fetch_timestamp()
                _release_cross_process_live_lock(resume_lock_fh)

    if not cache_only:
        combined_query = " ".join(search_queries) if search_queries else query
        search_sec = time.perf_counter() - t_search0
        _log(
            f"Search ({search_source}) took {search_sec:.2f}s "
            f"({len(videos)} unique candidates from {len(search_queries)} phrasing(s))",
            quiet=quiet,
        )

        # 2. Pre-rank & optionally budget live caption fetches (`--fetch-all` fetches all eligible candidates)
        q_tokens = _query_tokens(combined_query)
        cached_queue: list[dict] = []
        trusted_uncached_scored: list[tuple[float, dict]] = []
        new_uncached_scored: list[tuple[float, dict]] = []
        skipped_prefilter = 0

        for v in videos:
            is_trusted = bool(v.get("trusted_channel"))
            if is_version_mismatch(combined_query, v.get("title") or "", description=v.get("description") or ""):
                v["transcript"] = []
                v["lang"] = "none"
                v["fetch_status"] = "skipped:version_mismatch"
                skipped_prefilter += 1
                continue
            if lang == "en" and _looks_non_english_spoken(
                v.get("title") or "", v.get("description") or "", v.get("channel") or "", query=combined_query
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
                phrasing_bonus = 0.10 * min(3, max(0, len(v.get("matched_queries") or []) - 1))
                prior_score = 0.65 * t_cov + 0.35 * v_conf + phrasing_bonus
                if is_trusted:
                    trusted_uncached_scored.append((prior_score, v))
                else:
                    new_uncached_scored.append((prior_score, v))

        trusted_uncached_scored.sort(key=lambda pair: pair[0], reverse=True)
        new_uncached_scored.sort(key=lambda pair: pair[0], reverse=True)
        if queue_only:
            # `--queue-only`: do NOT fetch any transcripts; save all eligible uncached candidates as pending
            selected_uncached = []
            for _, v in trusted_uncached_scored + new_uncached_scored:
                v["transcript"] = []
                v["lang"] = "none"
                v["fetch_status"] = "queued:pending"
            for v in cached_queue:
                cached = get_cached_transcript(v["id"], db_path=db_path)
                if cached is not None:
                    v["transcript"], v["lang"] = cached
                    v["fetch_status"] = "cached"
                    update_video_metadata(v, db_path=db_path)
                    if v["transcript"] and not has_indexed_chunks(v["id"], db_path=db_path):
                        index_transcript_chunks(v["id"], v["transcript"], lang=v["lang"], db_path=db_path)
        elif fetch_all:
            selected_uncached = [v for _, v in trusted_uncached_scored] + [v for _, v in new_uncached_scored]
            budget_deferred: list[dict] = []
        else:
            live_budget = max(top_k + 2, 5)
            # Always queue relevant trusted-channel candidates AND preserve slots for new teachers
            new_slots = max(2, live_budget - len(trusted_uncached_scored))
            selected_uncached = [v for _, v in trusted_uncached_scored] + [v for _, v in new_uncached_scored[:new_slots]]
            budget_deferred = [v for _, v in new_uncached_scored[new_slots:]]
            for v in budget_deferred:
                v["transcript"] = []
                v["lang"] = "none"
                v["fetch_status"] = "skipped:fetch_budget"
                skipped_prefilter += 1

        fetch_queue = [] if queue_only else (cached_queue + selected_uncached)

        if skipped_prefilter:
            _log(
                f"Pre-ranked candidates: {len(cached_queue)} cached, {len(selected_uncached)} live queue, "
                f"{skipped_prefilter} skipped/deferred.",
                quiet=quiet,
            )

        # 3. Serialized live fetch (1 at a time) with uncapped gap, adaptive cooldown & circuit breaker
        t_fetch0 = time.perf_counter()
        in_cd = is_in_cooldown(cooldown_file=eff_cooldown)
        if in_cd and not queue_only:
            _log("Adaptive IpBlocked cooldown active; using cache + metadata fallback.", quiet=quiet)

        _RESOLVED_STATUSES = {
            "cached",
            "fetched",
            "no_captions",
            "skipped:non_en_track",
            "cached:non_en_skip",
        }

        def _partition_state() -> tuple[list[dict], list[dict]]:
            done_list: list[dict] = []
            pending_list: list[dict] = []
            for item in videos:
                st = str(item.get("fetch_status") or "")
                if st in ("skipped:non_en_title", "skipped:min_views", "skipped:version_mismatch"):
                    continue
                if st in _RESOLVED_STATUSES:
                    done_list.append(item)
                else:
                    pending_list.append(item)
            return done_list, pending_list

        def _persist_candidates_state() -> tuple[list[dict], list[dict]]:
            nonlocal needs_search_saved
            done_list, pending_list = _partition_state()
            if videos:
                save_query_candidates_state(
                    query,
                    done_videos=done_list,
                    pending_videos=pending_list,
                    lang=lang,
                    min_views=min_views,
                    queries=search_queries,
                    requested_at=query_requested_at,
                    db_path=db_path,
                )
            elif query:
                # No search results were obtained (e.g. during cooldown): save as `needs_search`
                # with all phrasings so `--resume` or `worker` can run the search after cooldown.
                save_needs_search_query(
                    query,
                    queries=search_queries,
                    lang=lang,
                    min_views=min_views,
                    max_results=max_results,
                    topic=topic,
                    trusted_channels=active_trusted,
                    requested_at=query_requested_at,
                    db_path=db_path,
                )
                needs_search_saved = True
                log_event(
                    step="needs_search_saved",
                    status="needs_search",
                    detail=f"query={query!r} phrasings={len(search_queries)}",
                    log_path=log_path,
                )
            return done_list, pending_list

        if queue_only:
            done_for_save, pending_for_save = _persist_candidates_state()
            cancelled_early = 0
            circuit_broken = False
            fetch_sec = 0.0
            log_event(
                step="queue_only",
                status="queued",
                detail=f"query={query!r} cached={len(done_for_save)} pending={len(pending_for_save)}",
                log_path=log_path,
            )
            _log(
                f"Queued {len(pending_for_save)} pending candidate(s) for {query!r} ({len(done_for_save)} already cached; 0 transcripts fetched).",
                quiet=quiet,
            )
        else:
            sem = asyncio.Semaphore(1)
            english_only = lang == "en"
            tasks = [
                asyncio.create_task(
                    fetch_one(
                        v,
                        sem,
                        fetch_timeout=fetch_timeout,
                        db_path=db_path,
                        quiet=quiet,
                        skip_live_youtube=in_cd,
                        english_only=english_only,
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
                    if status in ("fetched", "no_captions", "skipped:non_en_track"):
                        _persist_candidates_state()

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
                            combined_query, limit=100, db_path=db_path, lang=lang, video_ids=[x["id"] for x in arrived]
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
                for t in tasks:
                    if not t.done():
                        t.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

                if circuit_broken:
                    for v in fetch_queue:
                        if v.get("fetch_status") in (None, "cancelled_early"):
                            v["fetch_status"] = breaker_status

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
    raw_chunks = search_transcript_chunks(combined_query, limit=300, db_path=db_path, lang=lang, video_ids=target_ids)
    distinct = select_distinct_moments(raw_chunks, max_per_video=max(1, moments_per_video))
    for item in distinct:
        item["match_source"] = "transcript"

    _tr_text_cache: dict[str, str] = {}

    def _cached_transcript_text(vid_id: str) -> str:
        if vid_id not in _tr_text_cache:
            cached_tr = get_cached_transcript(vid_id, db_path=db_path)
            _tr_text_cache[vid_id] = " ".join((s.get("text") or "") for s in cached_tr[0]) if cached_tr else ""
        return _tr_text_cache[vid_id]

    distinct = [
        item for item in distinct
        if not is_version_mismatch(
            combined_query,
            item.get("title") or (video_by_id.get(item["video_id"]) or {}).get("title") or "",
            transcript_text=_cached_transcript_text(item["video_id"]),
            description=(video_by_id.get(item["video_id"]) or {}).get("description") or "",
        )
        and passes_topic_relevance(
            combined_query,
            item.get("title") or (video_by_id.get(item["video_id"]) or {}).get("title") or "",
            transcript_text=_cached_transcript_text(item["video_id"]),
            matched_snippet=item.get("matched_snippet") or "",
        )
    ]

    if lang == "en":
        distinct = [
            item for item in distinct
            if not _looks_non_english_spoken(
                item.get("title") or "",
                (video_by_id.get(item["video_id"]) or {}).get("description") or "",
                (video_by_id.get(item["video_id"]) or {}).get("channel") or item.get("channel") or "",
                query=combined_query,
            )
        ]
    if min_views > 0:
        distinct = [item for item in distinct if (item.get("views") or 0) >= min_views]

    ranked = score_rrf_results(distinct) if (use_rrf and moments_per_video == 1) else score_blend_results(distinct)

    # 5. Metadata BM25 fallback for transiently blocked videos
    transient_blocked = [v for v in videos if str(v.get("fetch_status", "")).startswith("transient:")]
    if transient_blocked and len(ranked) < top_k:
        fb_pool = [
            v for v in transient_blocked
            if not is_version_mismatch(combined_query, v.get("title") or "", description=v.get("description") or "")
            and passes_topic_relevance(combined_query, v.get("title") or "", transcript_text=v.get("description") or "")
        ]
        if lang == "en":
            fb_pool = [
                v for v in fb_pool
                if not _looks_non_english_spoken(
                    v.get("title") or "", v.get("description") or "", v.get("channel") or "", query=combined_query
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
                    combined_query,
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

    # 6. Select relevant trusted-channel videos alongside new teachers, and build 3x1-min samples
    def _is_item_trusted(h: dict) -> bool:
        meta = video_by_id.get(h["video_id"], {})
        if meta.get("trusted_channel"):
            return True
        return is_trusted_channel(meta.get("channel") or h.get("channel") or "", active_trusted)

    def _select_with_trusted(pool: list[dict], k: int) -> list[dict]:
        trusted_hits = [
            item for item in pool
            if _is_item_trusted(item)
            and (
                item.get("match_source") == "transcript"
                or float(item.get("bm25_score") or 0.0) > 0.0
            )
        ]
        if not trusted_hits:
            return pool[:k]
        trusted_keys = {(item["video_id"], item.get("start_sec")) for item in trusted_hits}
        new_hits = [item for item in pool if (item["video_id"], item.get("start_sec")) not in trusted_keys]
        min_new = min(len(new_hits), max(2, k // 2))
        new_slots = max(k - len(trusted_hits), min_new)
        combined = trusted_hits + new_hits[:new_slots]
        combined.sort(key=lambda x: float(x["blend_score"]), reverse=True)
        return combined

    candidate_pool = _select_with_trusted(ranked, max(top_k, 6 if use_rerank else top_k))
    enriched = []
    for h in candidate_pool:
        vid = h["video_id"]
        meta = video_by_id.get(vid, {})
        title_str = h.get("title") or meta.get("title") or ""
        start_s = int(h.get("start_sec") or 0)
        end_s = int(h.get("end_sec") or 0)
        url = f"https://www.youtube.com/watch?v={vid}"
        matched_moment_url = f"{url}&t={start_s}s" if start_s > 0 else url

        item_out: dict = {
            "video_id": vid,
            "title": title_str,
            "channel": meta.get("channel") or h.get("channel") or "",
            "trusted_channel": _is_item_trusted(h),
            "matched_queries": list(meta.get("matched_queries") or [query]),
            "url": url,
            "matched_moment_sec": start_s,
            "matched_moment_timestamp": _format_timestamp(start_s),
            "matched_moment_url": matched_moment_url,
            "duration_sec": meta.get("duration") if meta.get("duration") is not None else h.get("duration"),
            "views": h.get("views"),
            "upload_timestamp": h.get("timestamp") or meta.get("upload_date"),
            "lang": h.get("lang") or meta.get("lang") or "unknown",
            "match_source": h.get("match_source", "transcript"),
            "start_sec": start_s,
            "end_sec": end_s,
            "blend_score": round(float(h["blend_score"]), 4),
            "bm25_score": round(float(h.get("bm25_score") or 0.0), 3),
            "matched_snippet": re.sub(r"\s+", " ", (h.get("matched_snippet") or "")).strip(),
        }

        if h.get("match_source") == "transcript":
            if window_sec is None:
                # Full-transcript escalation (`--window-sec 0`): emit `excerpt` only (no duplicate `samples`)
                ctx = get_context_window(vid, 0.0, window_sec=None, db_path=db_path)
                excerpt = re.sub(r"\s+", " ", " ".join((s.get("text") or "").strip() for s in ctx)).strip()
                if max_excerpt_chars > 0 and len(excerpt) > max_excerpt_chars:
                    excerpt = excerpt[:max_excerpt_chars].rsplit(" ", 1)[0] + "..."
                item_out["excerpt"] = excerpt
            else:
                # Default mode: emit 3x1-min teaching samples ONLY (no duplicate `excerpt` copy)
                per_sample_cap = (max_excerpt_chars // 3) if max_excerpt_chars > 0 else 0
                item_out["samples"] = get_transcript_samples(
                    vid,
                    sample_sec=sample_sec,
                    max_sample_chars=per_sample_cap,
                    db_path=db_path,
                    query=combined_query,
                    title=title_str,
                )
        else:
            excerpt = re.sub(
                r"\s+",
                " ",
                (
                    h.get("clean_excerpt")
                    or _clean_description_excerpt(meta.get("description") or "", h.get("matched_snippet") or "", q_tokens=q_tokens)
                ).strip(),
            )
            if max_excerpt_chars > 0 and len(excerpt) > max_excerpt_chars:
                excerpt = excerpt[:max_excerpt_chars].rsplit(" ", 1)[0] + "..."
            item_out["samples"] = []
            item_out["excerpt"] = excerpt

        enriched.append(item_out)

    if use_rerank and enriched:
        enriched = _apply_optional_reranker(combined_query, enriched, quiet=quiet)
        for item in enriched:
            item["blend_score"] = round(float(item["blend_score"]), 4)
        final_results = _select_with_trusted(enriched, top_k)
    else:
        final_results = _select_with_trusted(enriched, top_k)

    eff_pending_count = len(pending_for_save) + (1 if needs_search_saved else 0)
    is_provisional = (
        search_blocked_by_cooldown
        or needs_search_saved
        or bool(pending_for_save)
        or any(r.get("match_source") == "metadata_fallback" for r in final_results)
    )
    total_sec = time.perf_counter() - t_total0
    log_event(
        step="query_done",
        status="provisional" if is_provisional else "complete",
        elapsed_ms=total_sec * 1000.0,
        detail=f"query={query!r} results={len(final_results)} pending={eff_pending_count} needs_search={needs_search_saved} blocked={len(transient_blocked)}",
        log_path=log_path,
    )

    return {
        "query": query,
        "queries": search_queries,
        "search_source": search_source,
        "queue_only": queue_only,
        "cache_only": cache_only,
        "needs_search": needs_search_saved,
        "candidates_searched": len(videos),
        "raw_candidates_before_merge": raw_candidates_before_merge,
        "trusted_channels_configured": len(active_trusted),
        "transient_blocked_count": len(transient_blocked),
        "cancelled_early_count": cancelled_early,
        "pending_count": eff_pending_count,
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
    sample_sec: float = 60.0,
    max_excerpt_chars: int = 3000,
    scope_to_search: bool = True,
    min_views: int = 0,
    use_rrf: bool = False,
    moments_per_video: int = 1,
    use_rerank: bool = False,
    trusted_channels: list[str] | None = None,
    trusted_file=None,
    requested_at: float | None = None,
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
            sample_sec=sample_sec,
            max_excerpt_chars=max_excerpt_chars,
            scope_to_search=scope_to_search,
            min_views=min_views,
            use_rrf=use_rrf,
            moments_per_video=moments_per_video,
            use_rerank=use_rerank,
            trusted_channels=trusted_channels,
            trusted_file=trusted_file,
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
