"""Command-line interface for `ytsift`.

Stream & exit-code contract (macOS / Linux):
- `stdout`: clean results ONLY (human cards by default, or valid JSON with `--json`).
- `stderr`: progress & timing diagnostics (silenced with `-q` / `--quiet`).
- Exit codes: `0` = results returned, `1` = no matches / error, `130` = Ctrl+C.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys

from . import __version__
from .engine import DB_PATH, list_pending_queries, remove_pending_query, resume_all_pending, search_and_rank
from .fetch import DEFAULT_FETCH_GAP_MAX, DEFAULT_FETCH_GAP_MIN
from .trusted import add_trusted_channel, load_trusted_channels, remove_trusted_channel, resolve_trusted_path
from .worker import (
    DEFAULT_WORKER_GAP_MAX,
    DEFAULT_WORKER_GAP_MIN,
    DEFAULT_WORKER_MAX_PER_HOUR,
    run_worker,
)


def _fmt_duration(seconds: int | float | None) -> str:
    if not seconds:
        return "?:??"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ytsift",
        description="Search YouTube, rank full transcripts with BM25 + traction, and return lesson links + 3x1-min teaching samples for humans & AI agents.",
        epilog="Queue worker: run `ytsift worker --help` to slowly drain pending queries in the background.",
    )
    p.add_argument("query", nargs="*", help="Study topic or search query (or 1-based index with --resume)")
    p.add_argument(
        "-Q",
        "--query",
        dest="extra_queries",
        action="append",
        default=[],
        metavar="PHRASING",
        help="Additional search phrasing for the same topic (repeatable; duplicates merged before fetching)",
    )
    p.add_argument("--topic", default=None, metavar="NAME", help="Short topic name used when searching trusted channels (auto-derived if omitted)")
    p.add_argument("-n", "--top-k", type=int, default=5, help="Number of ranked results to return (default: 5)")
    p.add_argument("-m", "--max-results", type=int, default=12, help="Candidate videos per search phrasing (default: 12)")
    p.add_argument("--fetch-all", action="store_true", help="Fetch captions for all eligible candidates instead of capping at top-k + 2")
    p.add_argument("--queue-only", action="store_true", help="Search and save eligible candidates as pending without fetching any transcripts")
    p.add_argument("--cache-only", action="store_true", help="Rank only already-cached local transcripts (no searches, no fetches, no queue changes)")
    p.add_argument("--resume", action="store_true", help="Resume one saved pending query (by name, 1-based index, or newest if omitted)")
    p.add_argument("--list-pending", action="store_true", help="List every saved query that still has pending candidates (newest first)")
    p.add_argument("--remove-pending", action="append", default=[], metavar="QUERY_OR_INDEX", help="Remove an individual pending query by exact name or 1-based --list-pending index (repeatable)")
    p.add_argument("--resume-all", action="store_true", help="Resume every saved pending query sequentially, stopping if cooldown trips")
    p.add_argument("--trust-channel", action="append", default=[], metavar="NAME", help="Include relevant videos from this trusted channel for this run (repeatable)")
    p.add_argument("--trusted-file", default=None, metavar="PATH", help="Override trusted-channels config file (default: ~/.config/ytsift/trusted_channels.json)")
    p.add_argument("--list-trusted", action="store_true", help="List configured trusted channels")
    p.add_argument("--add-trusted", default=None, metavar="NAME", help="Add a channel name to the trusted-channels config file")
    p.add_argument("--remove-trusted", default=None, metavar="NAME", help="Remove a channel name from the trusted-channels config file")
    p.add_argument("--json", action="store_true", help="Output structured JSON to stdout (for AI agents / jq)")
    p.add_argument("-q", "--quiet", action="store_true", help="Silence stderr progress logs")
    p.add_argument(
        "--sample-sec",
        type=float,
        default=60.0,
        help="Duration in seconds of each early/middle/late transcript sample (default: 60)",
    )
    p.add_argument(
        "--window-sec",
        type=float,
        default=180.0,
        help="Set to 0 to return the full transcript in excerpt instead of the 3x1-min samples",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=3000,
        help="Max characters across transcript samples/excerpt (0 = unlimited, default: 3000)",
    )
    p.add_argument("--timeout", type=float, default=6.0, help="Per-video transcript fetch timeout in seconds (default: 6.0)")
    p.add_argument("--concurrency", type=int, default=1, help="Live transcript fetch concurrency (enforced to 1 for rate-limit safety)")
    p.add_argument(
        "--fetch-gap-min",
        type=float,
        default=DEFAULT_FETCH_GAP_MIN,
        metavar="SEC",
        help="Minimum uncapped gap in seconds between live caption fetches (default: 5.0)",
    )
    p.add_argument(
        "--fetch-gap-max",
        type=float,
        default=DEFAULT_FETCH_GAP_MAX,
        metavar="SEC",
        help="Maximum uncapped gap in seconds between live caption fetches (default: 10.0)",
    )
    p.add_argument("--min-views", type=int, default=0, metavar="N", help="Filter out videos with fewer than N views (e.g. --min-views 1000)")
    p.add_argument(
        "--early-exit",
        type=int,
        default=None,
        metavar="HITS",
        help="Cancel remaining slow fetches once HITS confident videos arrive (Pipeline F)",
    )
    p.add_argument("--rrf", action="store_true", help="Use Reciprocal Rank Fusion instead of reference-scale blend (Pipeline B)")
    p.add_argument("--moments", type=int, default=1, metavar="K", help="Max distinct timestamped moments per video (Pipeline E, default: 1)")
    p.add_argument("--rerank", action="store_true", help="Apply local Apple Silicon Cross-Encoder reranker on top hits (Pipeline D)")
    p.add_argument("--global-cache", action="store_true", help="Still searches/fetches live, but also ranks across older cached videos in SQLite (use --cache-only for pure offline local lookup)")
    p.add_argument("--all-langs", action="store_true", help="Include non-English transcripts in FTS5 search")
    p.add_argument("--log-path", default=None, metavar="PATH", help="Override structured JSONL event log path (default: ~/.cache/ytsift/events.jsonl)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__} (db: {DB_PATH})")
    return p


def _print_human(payload: dict) -> None:
    results = payload.get("results") or []
    t = payload["timings_sec"]
    pending_cnt = payload.get("pending_count", 0)
    if payload.get("needs_search"):
        status_tag = " [PROVISIONAL: needs search — run `ytsift --resume` or `ytsift worker` after cooldown]"
    elif payload.get("provisional"):
        status_tag = (
            f" [PROVISIONAL: {pending_cnt} pending — run `ytsift --resume` after cooldown]"
            if pending_cnt > 0
            else " [PROVISIONAL: incomplete due to active cooldown/fallback]"
        )
    else:
        status_tag = ""
    if payload.get("queue_only"):
        if payload.get("needs_search"):
            print(
                f"ytsift --queue-only: saved {payload['query']!r} as needs_search (cooldown active). "
                f"Run `ytsift worker` or `ytsift --resume` after cooldown."
            )
            return
        print(
            f"ytsift --queue-only: queued {pending_cnt} pending candidate(s) for {payload['query']!r} "
            f"({len(results)} cached hit(s) ready, source={payload['search_source']}). "
            f"Run `ytsift worker` or `ytsift --resume` to fetch."
        )
        if not results:
            return
    print(
        f"ytsift: {len(results)} result(s) for {payload['query']!r} "
        f"[source={payload['search_source']}, total={t['total']:.2f}s, rank={t['rank']*1000:.1f}ms]{status_tag}"
    )
    print("-" * 80)
    for idx, r in enumerate(results, 1):
        views = f"{r['views']:,}" if isinstance(r.get("views"), int) else "?"
        dur = _fmt_duration(r.get("duration_sec"))
        ch = f" · {r['channel']}" if r.get("channel") else ""
        trust_badge = " [trusted]" if r.get("trusted_channel") else ""
        src_badge = " [metadata-fallback]" if r.get("match_source") == "metadata_fallback" else ""
        print(
            f"{idx}. {r['title']}{ch} ({dur}, {views} views, score={r['blend_score']:.3f}){trust_badge}{src_badge}"
        )
        print(f"   {r['url']}")
        if r.get("matched_snippet"):
            mm_ts = r.get("matched_moment_timestamp") or f"{r['start_sec']}s"
            mm_url = r.get("matched_moment_url") or r["url"]
            print(f"   Match @ {mm_ts} ({mm_url}): {r['matched_snippet']}")
        samples = r.get("samples") or []
        if samples:
            for smp in samples:
                preview = smp["text"][:180] + ("..." if len(smp["text"]) > 180 else "")
                print(f"   [{smp['position']} {smp['timestamp']}] {preview}")
        elif r.get("excerpt"):
            preview = r["excerpt"][:280] + ("..." if len(r["excerpt"]) > 280 else "")
            print(f"   Excerpt: {preview}")
        if idx < len(results):
            print()


def _print_pending_queries(pending: list[dict]) -> None:
    if not pending:
        print("ytsift: 0 pending queries.")
        return
    print(f"ytsift: {len(pending)} pending query(s):")
    print("-" * 80)
    for idx, item in enumerate(pending, 1):
        ts = datetime.fromtimestamp(item["updated_at"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lang_tag = item["lang"] if item["lang"] else "all"
        extra_n = max(0, len(item.get("queries") or []) - 1)
        extra_tag = f", +{extra_n} phrasing(s)" if extra_n else ""
        if item.get("needs_search"):
            print(
                f"{idx}. {item['query']!r} — [needs search] "
                f"(lang={lang_tag}{extra_tag}, updated={ts})"
            )
        else:
            print(
                f"{idx}. {item['query']!r} — {item['pending_count']} pending / {item['done_count']} done "
                f"(lang={lang_tag}{extra_tag}, updated={ts})"
            )


def _print_resume_all_human(summary: dict) -> None:
    runs = summary.get("runs") or []
    rem = summary.get("remaining_pending_queries") or []
    if not runs:
        if summary.get("stopped_by_cooldown"):
            print(f"ytsift: cooldown active — {len(rem)} pending query(s) remain.")
        else:
            print("ytsift: no pending queries to resume.")
        return
    for idx, run in enumerate(runs):
        if idx > 0:
            print("\n" + "=" * 80 + "\n")
        _print_human(run)
    print("\n" + "=" * 80)
    print(
        f"ytsift --resume-all: {summary['queries_completed']}/{summary['queries_attempted']} completed, "
        f"{len(rem)} pending query(s) remaining [{summary['ranking_status'].upper()}]"
    )


def build_worker_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ytsift worker",
        description="Slowly drain saved pending queries one live fetch at a time, sharing lock/cooldown and never creating searches.",
    )
    p.add_argument("--gap-min", type=float, default=DEFAULT_WORKER_GAP_MIN, metavar="SEC", help="Minimum uncapped gap between live fetches (default: 15.0)")
    p.add_argument("--gap-max", type=float, default=DEFAULT_WORKER_GAP_MAX, metavar="SEC", help="Maximum uncapped gap between live fetches (default: 30.0)")
    p.add_argument("--max-per-hour", type=int, default=DEFAULT_WORKER_MAX_PER_HOUR, metavar="N", help="Max live YouTube fetches per rolling hour (0 = unlimited, default: 30)")
    p.add_argument("--timeout", type=float, default=6.0, help="Per-video transcript fetch timeout in seconds (default: 6.0)")
    p.add_argument("--poll-sec", type=float, default=10.0, metavar="SEC", help="Sleep interval when queue is empty or waiting on cooldown/cap (default: 10.0)")
    p.add_argument("--once", action="store_true", help="Stop once the queue is empty, cooldown is active, or hourly cap is reached")
    p.add_argument("--max-items", type=int, default=None, metavar="N", help="Stop after processing at most N pending items")
    p.add_argument("--json", action="store_true", help="Output worker summary as JSON")
    p.add_argument("-q", "--quiet", action="store_true", help="Silence stderr progress logs")
    p.add_argument("--log-path", default=None, metavar="PATH", help="Override structured JSONL event log path")
    return p


def _run_worker_cli(argv: list[str]) -> int:
    parser = build_worker_parser()
    args = parser.parse_args(argv)
    eff_db = os.environ.get("YTSIFT_DB_PATH") or DB_PATH
    gap_min = max(0.0, args.gap_min)
    gap_max = max(gap_min, args.gap_max)
    try:
        summary = run_worker(
            gap_min=gap_min,
            gap_max=gap_max,
            max_per_hour=max(0, args.max_per_hour),
            fetch_timeout=max(1.0, args.timeout),
            poll_sec=max(0.5, args.poll_sec),
            once=args.once,
            max_items=args.max_items,
            db_path=eff_db,
            quiet=args.quiet,
            log_path=args.log_path,
        )
    except KeyboardInterrupt:
        print("Worker interrupted. Resolved transcripts and remaining pending queries stay saved.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ytsift worker error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        rem = summary.get("remaining_pending_queries") or []
        print(
            f"ytsift worker: processed={summary['processed']}, resolved={summary['resolved']}, "
            f"live_fetches={summary['live_fetches']}, stop_reason={summary['stop_reason']}, "
            f"remaining_queries={len(rem)}"
        )
    return 0


def _resolve_pending_target(target: str, pending: list[dict]) -> str:
    clean = target.strip()
    if clean.isdigit():
        idx = int(clean)
        if 1 <= idx <= len(pending):
            return pending[idx - 1]["query"]
    return clean


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "worker":
        return _run_worker_cli(raw_argv[1:])

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    query = " ".join(args.query).strip()

    eff_db = os.environ.get("YTSIFT_DB_PATH") or DB_PATH

    if args.add_trusted:
        added, channels = add_trusted_channel(args.add_trusted, trusted_file=args.trusted_file)
        if args.json:
            print(json.dumps({"added": added, "channel": args.add_trusted.strip(), "trusted_channels": channels}, indent=2, ensure_ascii=False))
        else:
            verb = "Added" if added else "Already trusted"
            print(f"ytsift: {verb} {args.add_trusted.strip()!r} ({len(channels)} trusted channel(s) in {resolve_trusted_path(args.trusted_file)})")
        return 0

    if args.remove_trusted:
        removed, channels = remove_trusted_channel(args.remove_trusted, trusted_file=args.trusted_file)
        if args.json:
            print(json.dumps({"removed": removed, "channel": args.remove_trusted.strip(), "trusted_channels": channels}, indent=2, ensure_ascii=False))
        else:
            verb = "Removed" if removed else "Not found"
            print(f"ytsift: {verb} {args.remove_trusted.strip()!r} ({len(channels)} trusted channel(s))")
        return 0

    if args.list_trusted:
        channels = load_trusted_channels(trusted_file=args.trusted_file, extra=args.trust_channel)
        if args.json:
            print(json.dumps({"trusted_channels": channels, "path": str(resolve_trusted_path(args.trusted_file))}, indent=2, ensure_ascii=False))
        elif not channels:
            print(f"ytsift: 0 trusted channels configured ({resolve_trusted_path(args.trusted_file)}).")
        else:
            print(f"ytsift: {len(channels)} trusted channel(s) ({resolve_trusted_path(args.trusted_file)}):")
            for idx, ch in enumerate(channels, 1):
                print(f"{idx}. {ch}")
        return 0

    if args.remove_pending:
        snapshot = list_pending_queries(db_path=eff_db)
        removed_entries = []
        for raw_target in args.remove_pending:
            resolved_q = _resolve_pending_target(raw_target, snapshot)
            deleted_rows = remove_pending_query(resolved_q, db_path=eff_db)
            removed_entries.append({"target": raw_target, "query": resolved_q, "deleted_rows": deleted_rows})
        remaining = list_pending_queries(db_path=eff_db)
        if args.json:
            print(json.dumps({"removed": removed_entries, "remaining_pending_queries": remaining}, indent=2, ensure_ascii=False))
        else:
            for item in removed_entries:
                if item["deleted_rows"]:
                    print(f"ytsift: removed pending query {item['query']!r} ({item['deleted_rows']} row(s)).")
                else:
                    print(f"ytsift: pending query not found: {item['query']!r}.")
        return 0

    if args.list_pending:
        pending = list_pending_queries(db_path=eff_db)
        if args.json:
            print(json.dumps({"pending_queries": pending}, indent=2, ensure_ascii=False))
        else:
            _print_pending_queries(pending)
        return 0

    if not query and not args.extra_queries and not (args.resume or args.resume_all):
        parser.error("query is required unless -Q, --resume, --resume-all, --list-pending, --remove-pending, --list-trusted, or `worker` is specified")

    if args.resume and query and query.isdigit():
        query = _resolve_pending_target(query, list_pending_queries(db_path=eff_db))

    window_sec = None if args.window_sec <= 0 else args.window_sec

    if args.resume_all:
        try:
            summary = resume_all_pending(
                top_k=max(1, args.top_k),
                fetch_timeout=max(1.0, args.timeout),
                fetch_gap_min=max(0.0, args.fetch_gap_min),
                fetch_gap_max=max(max(0.0, args.fetch_gap_min), args.fetch_gap_max),
                window_sec=window_sec,
                sample_sec=max(10.0, args.sample_sec),
                max_excerpt_chars=max(0, args.max_chars),
                scope_to_search=not args.global_cache,
                min_views=max(0, args.min_views),
                use_rrf=args.rrf,
                moments_per_video=max(1, args.moments),
                use_rerank=args.rerank,
                trusted_channels=args.trust_channel or None,
                trusted_file=args.trusted_file,
                db_path=eff_db,
                quiet=args.quiet,
                log_path=args.log_path,
            )
        except KeyboardInterrupt:
            print(
                "Interrupted. Finished fetches and remaining pending queries stay saved — run `ytsift --resume-all` later.",
                file=sys.stderr,
            )
            return 130
        except Exception as exc:
            print(f"ytsift error: {exc}", file=sys.stderr)
            return 1

        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            _print_resume_all_human(summary)
        return 0 if any(r.get("results") for r in (summary.get("runs") or [])) else 1

    try:
        payload = search_and_rank(
            query=query,
            queries=args.extra_queries or None,
            topic=args.topic,
            max_results=max(1, args.max_results),
            top_k=max(1, args.top_k),
            max_concurrency=1,
            fetch_timeout=max(1.0, args.timeout),
            fetch_gap_min=max(0.0, args.fetch_gap_min),
            fetch_gap_max=max(max(0.0, args.fetch_gap_min), args.fetch_gap_max),
            fetch_all=args.fetch_all,
            queue_only=args.queue_only,
            cache_only=args.cache_only,
            resume=args.resume,
            early_exit_hits=args.early_exit,
            window_sec=window_sec,
            sample_sec=max(10.0, args.sample_sec),
            max_excerpt_chars=max(0, args.max_chars),
            scope_to_search=not args.global_cache,
            lang=None if args.all_langs else "en",
            min_views=max(0, args.min_views),
            use_rrf=args.rrf,
            moments_per_video=max(1, args.moments),
            use_rerank=args.rerank,
            trusted_channels=args.trust_channel or None,
            trusted_file=args.trusted_file,
            db_path=eff_db,
            quiet=args.quiet,
            log_path=args.log_path,
        )
    except KeyboardInterrupt:
        print(
            "Interrupted. Finished fetches and pending candidates stay saved — run `ytsift --resume` to continue.",
            file=sys.stderr,
        )
        return 130
    except Exception as exc:
        print(f"ytsift error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_human(payload)

    if args.queue_only:
        return 0 if (payload.get("needs_search") or payload.get("pending_count", 0) > 0 or payload.get("candidates_searched", 0) > 0 or payload.get("results")) else 1
    return 0 if payload.get("results") else 1


if __name__ == "__main__":
    raise SystemExit(main())
