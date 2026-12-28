# AGENTS.md — Contributor & Coding-Agent Guide for `ytsift`

Guidelines for AI coding agents and contributors modifying this repository.

## Project Layout

- `src/ytsift/engine.py` — Thin pipeline orchestrator (multi-phrasing search & dedup, trusted-channel discovery/inclusion, `--resume`/`--resume-all`, candidate budgeting / `--fetch-all`, circuit breaker, provisional state, ranking, and early/middle/late 1-minute sampling).
- `src/ytsift/trusted.py` — Trusted-channels config (`~/.config/ytsift/trusted_channels.json`, empty by default) and normalized channel matching.
- `src/ytsift/worker.py` — Slow background queue drainer (`ytsift worker`) sharing `.live_fetch.lock`, `.last_fetch_ts`, and `.block_until` with configurable gap and rolling hourly cap (never initiates searches).
- `src/ytsift/fetch.py` — Search backends (Invidious + `yt-dlp`), strictly serialized cross-process live caption fetcher with uncapped 5–10s pacing, first-block `15m → 30m → 60m` race-safe cooldowns, worker-exit-before-lock-release guarantee, and per-hop HTTP instrumentation.
- `src/ytsift/cache.py` — SQLite (WAL) + FTS5 (`porter unicode61`) chunk index, `pending_fetches` resume queue, expiring `non_english_skips`, and `channel_sentence_fingerprints`.
- `src/ytsift/rank.py` — BM25 + traction blend / RRF, structural spoken-language detection, and optional Cross-Encoder reranker.
- `src/ytsift/fallback.py` — Zero-blocklist Title/Description/Chapter BM25 fallback (never runs `yt-dlp` during blocks or cooldowns).
- `src/ytsift/events.py` — Structured JSONL event logger (`~/.cache/ytsift/events.jsonl`) recording `time`, `video_id`, `step`, `status`, and `error`.
- `src/ytsift/cli.py` — `argparse` CLI entry point (`ytsift`).
- `SKILL.md` — End-user agent skill file teaching AI assistants how to invoke `ytsift` from `$PATH`.
- `benchmarks/` — Standalone ablation scripts (`pipeline_A` through `pipeline_F`) importing directly from `ytsift.engine`.
- `tests/test_engine.py` — Offline `unittest` suite (zero network calls).

## Non-Negotiable Invariants

1. **Strict `stdout` vs. `stderr` separation:**
   - `stdout` is reserved exclusively for final results (human cards or `--json` output).
   - Every progress, warning, fallback, or timing message **must** go to `sys.stderr` (and respect `quiet=True` / `-q`) so `ytsift "..." --json | jq` never breaks.
2. **youtube-transcript-api v1.x API:**
   - Always use the instance API (`YouTubeTranscriptApi().fetch(video_id)` / `.list(video_id)`), never the removed v0.x static method `YouTubeTranscriptApi.get_transcript(...)`.
3. **Permanent vs. transient error caching & rate-limit safety:**
   - Only cache permanent caption misses (`TranscriptsDisabled`, `NoTranscriptFound`, `VideoUnavailable`, `VideoUnplayable`) as `[]` / `lang="none"`.
   - **Never** persist transient network/rate-limit errors (`IpBlocked`, `RequestBlocked`, `SSLEOFError`, `TimeoutError`) into `transcripts`, or temporary Wi-Fi blocks will poison future runs.
   - Cache non-English/auto-dub skips strictly in `non_english_skips` with an expiry (never in `transcripts`) so `--all-langs` bypasses them cleanly.
   - Never let a successful fetch clear a cooldown written after that fetch started, never run fallback `yt-dlp` searches during blocks/cooldowns, and always enforce strictly 1 live fetch at a time with an uncapped configurable gap.
4. **Full-video indexing vs. payload windowing:**
   - Always index 100% of a video's transcript chunks in `transcript_chunks` so mid-lecture explanations remain searchable. Apply `--window-sec` / `--max-chars` trimming **only** when building outgoing excerpts.
5. **Keep core dependencies lightweight:**
   - Default `pip install -e .` must stay pure-Python (`youtube-transcript-api` + `yt-dlp`) with sub-50ms SQLite FTS5 ranking. Heavy neural dependencies (`torch`, `sentence-transformers`, `transformers`) belong strictly behind optional flags (`--rerank`, `[project.optional-dependencies] rerank`) or `benchmarks/`.

## Verification Commands

Run offline unit tests after any engine or CLI change:

```bash
python3 -m unittest discover -s tests -v
```

Verify `--json` stream purity:

```bash
ytsift "kalman filter intuition" -n 2 --json | python3 -m json.tool > /dev/null
```
