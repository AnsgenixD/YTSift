# AGENTS.md — Contributor & Coding-Agent Guide for `ytsift`

Guidelines for AI coding agents and contributors modifying this repository.

## Project Layout

- `src/ytsift/engine.py` — Core search (Invidious + `yt-dlp` fallback), concurrent `asyncio` transcript fetcher (`youtube-transcript-api` v1.x), SQLite + FTS5 (`porter unicode61`) full-transcript chunk index, traction-weighted BM25 / RRF ranker, and metadata fallback.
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
3. **Permanent vs. transient error caching:**
   - Only cache permanent caption misses (`TranscriptsDisabled`, `NoTranscriptFound`, `VideoUnavailable`, `VideoUnplayable`) as `[]` / `lang="none"`.
   - **Never** persist transient network/rate-limit errors (`IpBlocked`, `RequestBlocked`, `SSLEOFError`, `TimeoutError`) into `transcripts`, or temporary Wi-Fi blocks will poison future runs.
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
