---
name: ytsift
description: Search YouTube and rank full video transcripts locally using SQLite FTS5 BM25 + view/recency traction via the `ytsift` CLI on PATH. Use whenever the user asks to find high-signal YouTube tutorials, lectures, conference talks, timestamped explanations, or grounded video excerpts—avoiding low-view clickbait/AI slop, outdated tutorials, and non-English lectures behind English titles.
---

# ytsift — Agent Guide for Searching YouTube & Reading Transcripts

`ytsift` is a `$PATH` CLI tool that searches YouTube across one or more phrasings (via local Invidious or `yt-dlp`), merges duplicates before fetching, fetches full video captions strictly one at a time with an uncapped cross-process pacing gap (`5–10s` by default), indexes overlapping chunks in a local SQLite FTS5 cache (`~/.cache/ytsift/transcripts.db`), and returns ranked, timestamped `&t=<sec>s` links plus **three 1-minute transcript samples (`early`, `middle`, `late`)** so you can judge teaching quality directly from the speaker's words.

---

## 1. Study Workflow & Quick Start (Always Use `--json -q`)

When helping a user study a course, exam, or multi-topic goal:

1. **Read the syllabus first:** If the user shares a syllabus, course outline, PDF, or revision notes, read it completely before searching. Extract the exact modules, sub-topics, target processor/architecture/version identifiers (e.g. `8086`, `8051`, `ARM7`, `Python 3`), and prerequisite order.
2. **Ask preferences once:** Before running multi-topic searches, ask **once** for any unstated preferences — spoken language (English only vs. `--all-langs` / specific language variations), preferred style (quick overview vs. deep university lecture vs. worked exam/code examples), and any channels they already trust — then apply those answers across the whole session without re-asking on every topic.
3. **For multi-topic syllabus requests (3+ topics), use `--queue-only`:** Enqueue all syllabus topics with `--queue-only --json -q` (using `-Q` phrasings and `--topic` if trusted channels are set) so candidates are searched and saved as pending without fetching any transcripts upfront. Then either fetch the user's immediate priority topic (`ytsift "<current topic>" --resume --json -q`) or let `ytsift worker` slowly drain the queue in the background (newly requested topics run first, and the worker releases `.live_fetch.lock` during its pacing waits so interactive searches are never stuck behind it).
4. **For single-topic requests, run `ytsift` with `--json -q`** so `stdout` is pure JSON and `stderr` progress logs are silenced:

```bash
# Single topic:
ytsift "8086 stack operations push pop instructions" -Q "8086 stack pointer SP SS segment" -n 5 --json -q

# Multi-topic syllabus queueing (no live caption fetches yet):
ytsift "8086 architecture BIU EU" -Q "8086 memory segmentation" --queue-only --json -q
ytsift "8086 stack operations push pop" -Q "8086 SP SS segment" --queue-only --json -q
```

Exit codes: `0` = at least one match returned, `1` = no matches or error, `130` = interrupted. Keep the existing 1-at-a-time `5–10s` pacing and `15m → 30m → 60m` cooldown intact — never run parallel process storms or shorten pacing gaps.

---

## 2. How to Search YouTube Effectively

YouTube's native search optimizes for clicks and watch time, not instructional clarity. Follow these rules before calling `ytsift`:

### A. Use multiple search phrasings per topic (`-Q`), and never fire parallel storms
Jamming a whole syllabus bullet into one query dilutes YouTube's candidate pool, while firing parallel `ytsift` calls trips YouTube's caption throttle (`IpBlocked`). Instead, pass **2–3 distinct search phrasings** for one topic using `-Q` — `ytsift` merges duplicate videos *before* fetching and keeps the existing 1-at-a-time `5–10s` pacing and `15m → 30m → 60m` cooldown intact:
- **Bad (diluted):** `ytsift "assembler linker loader debugger in circuit emulator logic analyzer"`
- **Bad (self-throttling):** 4–6 parallel `ytsift` processes running at once
- **Good (multi-phrasing, deduplicated, polite):**
  ```bash
  ytsift "linker vs loader relocation" -Q "object file symbol resolution linking" -n 5 -m 8 --json -q
  ```
- **Trusted channels & promising teachers:** Relevant videos from channels in `~/.config/ytsift/trusted_channels.json` (managed via `--add-trusted`, `--remove-trusted`, `--list-trusted`, or per-run `--trust-channel`) are always included alongside newly discovered teachers. When a strong teacher emerges on one syllabus topic, also search for that promising teacher on related syllabus topics (or offer to add them to trusted channels) while still keeping newly discovered channels in the mix.
- **Search language variations when helpful:** If the user is open to non-English or bilingual explanations (e.g. Hindi/Hinglish/regional lectures), pass `--all-langs` and include **Hindi-script (Devanagari) search phrasings via `-Q`** (e.g. `-Q "8086 स्टैक पुश पॉप"` or `-Q "8086 इंटरप्ट वेक्टर टेबल"`) because Hindi YouTube ASR captions are transcribed in Devanagari script. Keep default strict English filtering when the user wants English only.

### B. Lead with exact technical identifiers & problem wording
`ytsift` uses Porter-stemmed SQLite FTS5 BM25 over spoken transcripts, so exact identifiers (`8086`, `ARM7TDMI`, `asyncio.Semaphore`, `sqlite fts5`, `youtube-transcript-api`) beat vague phrasing.
- **If BM25 misses a concept**, re-run once with standard textbook terminology (e.g., if `"map fake addresses to RAM"` finds poor matches, re-run with `"virtual memory paging"`).

### C. Use YouTube search operators strategically
Standard YouTube search operators work upstream during candidate retrieval:
- **Exact phrase (`"..."`)** — For exact error messages, library names, or concepts: `ytsift '"memory segmentation" 8086' --json -q`
- **Exclusion (`-word`)** — Drop clutter like Shorts or wrong skill levels: `ytsift "python asyncio -shorts -beginner" --json -q`
- **Title focus (`intitle:`)** — Force key terms into the video title (works intermittently on YouTube, strongest for specific frameworks): `ytsift 'intitle:"sqlite fts5" python' --json -q`
- **Year anchor for fast-moving tech** — Add the current year or version (`"2026"`, `v2`, `fastapi`) for libraries/frameworks that break across versions. For timeless theory (`BM25`, `8086`, `virtual memory`, `Kalman filter`), **omit** the year so classic lectures aren't filtered out.

> **Important `ytsift` FTS5 caveat:** Upstream YouTube/Invidious applies `-word` exclusions when returning candidates, *but* `ytsift`'s local FTS5 tokenizer currently extracts alphanumeric words (`\w+`) into `OR` tokens when scoring transcripts. Avoid stuffing lots of `-excluded` words into a query—one or two (`-shorts`) is fine.

### D. Match the query to the user's format
- Add `lecture`, `MIT`, or `course` for deep academic explanations.
- Add `tutorial` or `walkthrough` for hands-on coding.
- Add `vs` for comparisons (`RISC vs CISC`, `Harvard vs Von Neumann`).
- Keep `-m` (`--max-results`) at `6–10` when running multi-query study plans (5+ queries in one session). `ytsift` pre-filters non-English titles, expiring cached non-English skips (`non_english_skips`), and `< --min-views` videos *before* touching YouTube's caption endpoint, enforces strictly 1 live fetch at a time across processes with an uncapped `5–10s` gap (`--fetch-gap-min` / `--fetch-gap-max`), stops all live fetching on the **first** `IpBlocked`/`RequestBlocked` with an escalating cooldown (`15m → 30m → 60m`), and skips fallback `yt-dlp` searches during blocks or cooldowns.
- Use `--fetch-all` when you want every eligible candidate fetched (up to `-m`, default `12`, instead of the default `max(top_k + 2, 5)` = `7` live-fetch budget), inspect queues with `ytsift --list-pending --json -q`, and finish them after cooldown with `ytsift --resume` or `ytsift --resume-all`.
- For mainstream topics (JS, Python, OS, DSA), pass `--min-views 1000` (or `5000`) to guarantee zero 1–30 view reuploads slip into the top 3.

---

## 3. Sampling & Progressive Escalation

By default, `ytsift` indexes **100% of every video** in SQLite FTS5, then returns **three 1-minute samples (`early`, `middle`, `late`)** in `samples` with exact timestamps and `&t=<sec>s` URLs (without duplicating the sample text in `excerpt`). The `late` sample is anchored to the video's teaching portion via vocabulary coherence rather than trailing adverts or outros.

If the three 1-minute samples aren't enough, **escalate cheaply** (because the transcript is already cached locally, Steps 2–5 make almost no extra caption requests):

| Need | Command | Why |
| :--- | :--- | :--- |
| **Longer samples from early, middle, and late** | `ytsift "<query>" -n 3 --sample-sec 90 --max-chars 5400 --json -q` | Widens each of the 3 samples from 60s to 90s. |
| **Entire transcript of the top video(s)** | `ytsift "<query>" -n 1 --window-sec 0 --max-chars 0 --json -q` | `--window-sec 0` and `--max-chars 0` return the full transcript in `excerpt` (omitting `samples` to avoid duplication). Use only for `-n 1` or `-n 2` to avoid blowing up context. |
| **Multiple distinct sections inside a long lecture** | `ytsift "<query>" -n 6 --moments 2 --json -q` | Returns up to 2 non-overlapping moments (`>= 90s` apart) per video—great for 45–90 min talks/lectures. |
| **Study what is already collected locally (zero network/queue changes)** | `ytsift "<topic>" --cache-only --all-langs --json -q` | Queries **only** local SQLite transcripts — makes zero YouTube/Invidious searches, zero transcript fetches, and zero changes to `pending_fetches`. Use this whenever studying material the worker has already collected. |
| **Include older cached videos during a live search** | `ytsift "<follow-up>" -n 5 --global-cache --json -q` | **Still runs live search and fetching**, but widens ranking to include all previously cached videos in SQLite alongside current search hits. Do **not** use `--global-cache` when you want pure offline lookup — use `--cache-only` instead. |
| **Fetch every eligible candidate & resume after blocks** | `ytsift "<query>" --fetch-all --json -q`, `ytsift --list-pending --json -q`, `ytsift --resume-all --json -q` | Queues all eligible candidates up to `-m`, saves pending ones on block or Ctrl+C, lists every pending query, and resumes them all sequentially without re-searching YouTube. |
| **Non-English tutorials / lectures** | `ytsift "<query>" -n 5 --all-langs --json -q` | Default mode filters to native `en` captions and caches non-English skips with expiry. `--all-langs` bypasses `non_english_skips` completely. |
| **Higher top-1 semantic precision** *(optional)* | `ytsift "<query>" -n 5 --rerank --json -q` | Runs the local Cross-Encoder (`ms-marco-MiniLM-L6-v2`) if PyTorch/`sentence-transformers` is installed. Slower cold start (10–20s). |
| **Faster cold runs on large pools** | `ytsift "<query>" -m 20 --early-exit 5 --json -q` | Cancels slow remaining caption fetches once 5 confident hits arrive. |

If you only need a **specific cached `video_id`**'s full transcript with exact timestamps without running a new search:

```bash
python3 -c '
import json, sqlite3
from pathlib import Path
con = sqlite3.connect(Path.home() / ".cache/ytsift/transcripts.db")
row = con.execute("SELECT transcript_json FROM transcripts WHERE video_id = ?", ("VIDEO_ID",)).fetchone()
print(json.dumps(json.loads(row[0]), indent=2) if row else "NOT_CACHED")
'
```

*(Note: Never use `youtube-transcript-api` directly with the removed v0.x `get_transcript()` method—v1.x requires `YouTubeTranscriptApi().fetch(video_id)`.)*

---

## 4. Judging Teacher Quality & Verifying Results Before Answering

Do **not** blindly echo YouTube's or BM25's ordering. Read all three 1-minute samples (`early`, `middle`, `late`) for each candidate (covering both `trusted_channel: true` and newly discovered teachers) and explicitly judge each teacher on three pedagogical signals:

1. **Explains *why*:** Does the teacher motivate *why* the mechanism, design choice, or constraint exists (problem → trade-off → solution) rather than merely reading definitions or slides?
2. **Works through examples:** Does the teacher trace concrete numerical, code, memory, or state-transition examples step by step instead of staying purely abstract?
3. **Builds on earlier ideas:** Looking across `early → middle → late`, does the explanation scaffold progressively—connecting later mechanisms, edge cases, or proofs back to the intuition set up earlier?

**Evidence & rejection discipline:**
- **Quote evidence:** For every teacher you recommend (or reject as shallow/slide-reading), **quote a short verbatim line from the transcript samples along with its timestamp** (e.g. `at 4:30: "..."`) as concrete evidence of whether they explain *why*, work through examples, and build on earlier ideas. Never fabricate quotes or claim teaching qualities that do not appear in the samples.
- **Reject off-topic results:** Actively reject videos that cover a different processor, architecture, library version, or scope (e.g. an 8085 video for an 8086 syllabus unless it's a comparison, or a superficial summary when the syllabus requires register/circuit mechanics) rather than padding your list with weak matches.
- **Say when evidence is weak:** State plainly when your evidence is weak or incomplete — for example, when a result came from `metadata_fallback` (no spoken transcript samples), when `ranking_status` is `"provisional"` (`pending_count > 0`), when samples only touch part of the syllabus topic, or when only low-view/shallow candidates appeared — instead of overstating confidence.

Also verify four technical signals in the JSON before answering:

1. **`ranking_status` / `provisional` and `match_source`:**
   - `"ranking_status": "provisional"` (`"provisional": true`, `"pending_count" > 0`) → Some eligible candidates are still pending (e.g., due to budget, cooldown, or circuit breaker). Tell the user the ranking is provisional and offer to run `ytsift --resume` or `ytsift --resume-all` after the cooldown.
   - `"match_source": "transcript"` → Verified spoken-caption match with start-of-lesson `url`, separate `matched_moment_url` pointing to the best match, and grounded `samples`.
   - `"match_source": "metadata_fallback"` → YouTube temporarily throttled live caption fetching (`IpBlocked` / network timeout / campus Wi-Fi). Ranked by Title + Description + Channel BM25 (with YouTube chapter timestamps when available). **Tell the user transparently** when a pick came from metadata fallback rather than a verified transcript (and note that you could not judge teaching style from spoken samples).
2. **Stale / breaking-API check:**
   - Inspect `upload_timestamp` and the sample text for fast-moving libraries. A video with a great title can still teach a deprecated API (e.g., `get_transcript()` vs `YouTubeTranscriptApi().fetch()`). Prefer newer videos or warn the user if the transcript mentions legacy syntax.
3. **Low-view slop check:**
   - `ytsift` already applies a smooth traction penalty (`views / (views + 2500)`), which suppresses `<5k`-view keyword-stuffed AI slideshows. If every result still has very low views (`<1k`), your query is probably too long or too narrow—**simplify or add phrasings via `-Q` and re-run**.
4. **Link to the start of the lesson by default (and cite matched moments separately):**
   - Give the user the main `url` (`https://www.youtube.com/watch?v=...`, which starts at the beginning of the lesson so they aren't dropped near the end), and separately include `matched_moment_url` (which points to the matched moment) or sample timestamps when pointing to a specific explanation or quoted line, along with channel name (`[trusted]` vs. newly discovered), duration, view count, and your teacher-quality verdict.

---

## 5. Reference: Flags & JSON Schema

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--json -q` | — | Pure JSON on `stdout`, silent `stderr` (recommended for agents) |
| `-Q`, `--query` | `[]` | Extra search phrasing for the same topic (repeatable; duplicates merged before fetching) |
| `-n`, `--top-k` | `5` | Number of ranked results to return |
| `-m`, `--max-results` | `12` | Candidate videos per search phrasing |
| `--sample-sec` | `60` | Duration (seconds) of each `early`, `middle`, and `late` transcript sample |
| `--window-sec` | `180` | Set to `0` to return the full transcript in `excerpt` instead of the 3×1-min samples |
| `--max-chars` | `3000` | Max total characters across samples/excerpt (`0` = unlimited) |
| `--timeout` | `6.0` | Per-video transcript fetch timeout in seconds |
| `--concurrency` | `1` | Live caption fetch concurrency (enforced to `1` across processes for rate-limit safety) |
| `--fetch-gap-min` | `5.0` | Minimum uncapped gap (seconds) between consecutive live caption fetches (`YTSIFT_FETCH_GAP_MIN`) |
| `--fetch-gap-max` | `10.0` | Maximum uncapped gap (seconds) between consecutive live caption fetches (`YTSIFT_FETCH_GAP_MAX`) |
| `--fetch-all` | `False` | Queue all eligible uncached candidates up to `-m` (default `12`) instead of capping at `max(top_k + 2, 5)` (default `7`) |
| `--queue-only` | `False` | Search and save all eligible candidates as pending without fetching any transcripts (ideal for multi-topic syllabus queueing) |
| `--cache-only` | `False` | Rank only already-cached local SQLite transcripts — zero searches, zero fetches, zero queue changes (use to study collected material) |
| `--resume` | `False` | Resume one saved pending query (by exact name, 1-based `--list-pending` index, or newest if omitted) |
| `--list-pending` | `False` | List every saved query with pending candidates, newest/current first (`--json` supported) |
| `--remove-pending` | `[]` | Remove an individual pending query by exact name or 1-based index (keeps cached transcripts) |
| `--resume-all` | `False` | Resume every saved pending query sequentially, stopping immediately if cooldown trips |
| `ytsift worker` | — | Slowly drain `pending_fetches` (newest topic first) sharing lock & cooldown (`--gap-min`, `--gap-max`, `--max-per-hour`, `--once`); resolves user-saved `needs_search` queries after cooldown, never invents queries |
| `--topic` | auto | Short topic name used when searching trusted channels (auto-derived to 2–3 core terms if omitted) |
| `--trust-channel` | `[]` | Include relevant videos from this trusted channel for this run (repeatable) |
| `--trusted-file` | `~/.config/ytsift/trusted_channels.json` | Override trusted-channels config file (`YTSIFT_TRUSTED_CHANNELS`) |
| `--list-trusted` / `--add-trusted` / `--remove-trusted` | — | Inspect or edit configured trusted channels |
| `--min-views` | `0` | Hard filter dropping videos below `N` views (e.g. `--min-views 1000`) |
| `--early-exit` | `None` | Cancel remaining slow fetches once `HITS` confident matches arrive |
| `--moments` | `1` | Max distinct timestamped moments (`>= 90s` apart) per video |
| `--rrf` | `False` | Use Reciprocal Rank Fusion ($k=60$) instead of reference-scale blend |
| `--rerank` | `False` | Apply optional local Cross-Encoder reranker on top candidates |
| `--global-cache` | `False` | Still runs live search/fetching, while widening ranking to include older cached videos in SQLite (use `--cache-only` for pure local lookup) |
| `--all-langs` | `False` | Include non-English caption tracks and bypass `non_english_skips` cache |
| `--log-path` | `~/.cache/ytsift/events.jsonl` | Structured JSONL event log recording `time`, `video_id`, `step`, `status`, and `error` (`YTSIFT_LOG_PATH`) |

### JSON Output Schema

```json
{
  "query": "raft consensus algorithm explained",
  "queries": ["raft consensus algorithm explained", "raft leader election log replication"],
  "search_source": "invidious",
  "candidates_searched": 15,
  "raw_candidates_before_merge": 24,
  "trusted_channels_configured": 1,
  "transient_blocked_count": 0,
  "cancelled_early_count": 0,
  "pending_count": 0,
  "provisional": false,
  "ranking_status": "complete",
  "timings_sec": { "search": 1.12, "fetch": 98.18, "rank": 0.012, "total": 99.31 },
  "results": [
    {
      "video_id": "vYp4LYbnnW8",
      "title": "Designing for Understandability: The Raft Consensus Algorithm",
      "channel": "Diego Ongaro",
      "trusted_channel": false,
      "matched_queries": ["raft consensus algorithm explained", "raft leader election log replication"],
      "url": "https://www.youtube.com/watch?v=vYp4LYbnnW8",
      "matched_moment_sec": 163,
      "matched_moment_timestamp": "2:43",
      "matched_moment_url": "https://www.youtube.com/watch?v=vYp4LYbnnW8&t=163s",
      "duration_sec": 3628,
      "views": 116271,
      "upload_timestamp": 1482845184,
      "lang": "en",
      "match_source": "transcript",
      "start_sec": 163,
      "end_sec": 189,
      "blend_score": 0.6055,
      "bm25_score": 16.646,
      "matched_snippet": "...a new [consensus] [algorithm] that Diego and I designed called [Raft]...",
      "samples": [
        { "position": "early", "start_sec": 0, "end_sec": 59, "timestamp": "0:00", "url": "https://www.youtube.com/watch?v=vYp4LYbnnW8&t=0s", "text": "..." },
        { "position": "middle", "start_sec": 1700, "end_sec": 1760, "timestamp": "28:20", "url": "https://www.youtube.com/watch?v=vYp4LYbnnW8&t=1700s", "text": "..." },
        { "position": "late", "start_sec": 2657, "end_sec": 2719, "timestamp": "44:17", "url": "https://www.youtube.com/watch?v=vYp4LYbnnW8&t=2657s", "text": "..." }
      ]
    }
  ]
}
```
*(Note: `excerpt` is omitted when `samples` is returned so transcript text is never duplicated in JSON; `excerpt` is emitted only for `metadata_fallback` results or full-transcript `--window-sec 0` escalation.)*
