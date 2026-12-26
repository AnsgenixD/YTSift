"""Command-line interface for `ytsift`.

Stream & exit-code contract (macOS / Linux):
- `stdout`: clean results ONLY (human cards by default, or valid JSON with `--json`).
- `stderr`: progress & timing diagnostics (silenced with `-q` / `--quiet`).
- Exit codes: `0` = results returned, `1` = no matches / error, `130` = Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .engine import DB_PATH, search_and_rank


def _fmt_duration(seconds: int | float | None) -> str:
    if not seconds:
        return "?:??"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ytsift",
        description="Search YouTube, rank full transcripts with BM25 + traction, and return timestamped excerpts for humans & AI agents.",
    )
    p.add_argument("query", nargs="+", help="Study topic or search query")
    p.add_argument("-n", "--top-k", type=int, default=5, help="Number of ranked results to return (default: 5)")
    p.add_argument("-m", "--max-results", type=int, default=12, help="Candidate videos to inspect (default: 12)")
    p.add_argument("--json", action="store_true", help="Output structured JSON to stdout (for AI agents / jq)")
    p.add_argument("-q", "--quiet", action="store_true", help="Silence stderr progress logs")
    p.add_argument(
        "--window-sec",
        type=float,
        default=180.0,
        help="Transcript window (seconds) around best timestamp (0 = full transcript, default: 180)",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=1800,
        help="Max characters per transcript excerpt (0 = unlimited, default: 1800)",
    )
    p.add_argument("--timeout", type=float, default=6.0, help="Per-video transcript fetch timeout in seconds (default: 6.0)")
    p.add_argument("--concurrency", type=int, default=3, help="Max concurrent transcript fetches (default: 3)")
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
    p.add_argument("--global-cache", action="store_true", help="Search entire local SQLite cache instead of only current search candidates")
    p.add_argument("--all-langs", action="store_true", help="Include non-English transcripts in FTS5 search")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__} (db: {DB_PATH})")
    return p


def _print_human(payload: dict) -> None:
    results = payload.get("results") or []
    t = payload["timings_sec"]
    print(
        f"ytsift: {len(results)} result(s) for {payload['query']!r} "
        f"[source={payload['search_source']}, total={t['total']:.2f}s, rank={t['rank']*1000:.1f}ms]"
    )
    print("-" * 80)
    for idx, r in enumerate(results, 1):
        views = f"{r['views']:,}" if isinstance(r.get("views"), int) else "?"
        dur = _fmt_duration(r.get("duration_sec"))
        ch = f" · {r['channel']}" if r.get("channel") else ""
        src_badge = " [metadata-fallback]" if r.get("match_source") == "metadata_fallback" else ""
        print(
            f"{idx}. {r['title']}{ch} ({dur}, {views} views, score={r['blend_score']:.3f}){src_badge}"
        )
        print(f"   {r['url']}")
        if r.get("matched_snippet"):
            print(f"   Match @ {r['start_sec']}s: {r['matched_snippet']}")
        if r.get("excerpt"):
            preview = r["excerpt"][:280] + ("..." if len(r["excerpt"]) > 280 else "")
            print(f"   Excerpt: {preview}")
        if idx < len(results):
            print()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    query = " ".join(args.query).strip()
    if not query:
        parser.error("query must not be empty")

    window_sec = None if args.window_sec <= 0 else args.window_sec

    try:
        payload = search_and_rank(
            query=query,
            max_results=max(1, args.max_results),
            top_k=max(1, args.top_k),
            max_concurrency=max(1, args.concurrency),
            fetch_timeout=max(1.0, args.timeout),
            early_exit_hits=args.early_exit,
            window_sec=window_sec,
            max_excerpt_chars=max(0, args.max_chars),
            scope_to_search=not args.global_cache,
            lang=None if args.all_langs else "en",
            min_views=max(0, args.min_views),
            use_rrf=args.rrf,
            moments_per_video=max(1, args.moments),
            use_rerank=args.rerank,
            quiet=args.quiet,
        )
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ytsift error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_human(payload)

    return 0 if payload.get("results") else 1


if __name__ == "__main__":
    raise SystemExit(main())
