---
name: ytsift
description: Search YouTube and rank full video transcripts locally using SQLite FTS5 BM25 + view/recency traction via the `ytsift` CLI on PATH. Use whenever the user asks to find high-signal YouTube tutorials, lectures, conference talks, timestamped explanations, or grounded video excerpts—avoiding low-view clickbait/AI slop, outdated tutorials, and non-English lectures behind English titles.
---

# ytsift — Agent Guide for Searching YouTube & Reading Transcripts

`ytsift` is a `$PATH` CLI tool that searches YouTube (via local Invidious or `yt-dlp`), fetches full video captions strictly one at a time with an uncapped cross-process pacing gap (`5–10s` by default), indexes overlapping chunks in a local SQLite FTS5 cache (`~/.cache/ytsift/transcripts.db`), and returns ranked, timestamped `&t=<sec>s` links plus token-budgeted transcript excerpts.

---

## 1. Quick Start (Always Use `--json -q`)

Always pass `--json -q` so `stdout` is pure JSON and `stderr` progress logs are silenced:

```bash
ytsift "8086 stack operations push pop instructions" -n 5 --json -q
```

Exit codes: `0` = at least one match returned, `1` = no matches or error, `130` = interrupted.

---

## 2. How to Search YouTube Effectively

YouTube's native search optimizes for clicks and watch time, not instructional clarity. Follow these rules before calling `ytsift`:

### A. Split compound topics — but run sequentially (or max 2 at once with `-m 8`)
Jamming a whole syllabus bullet into one query dilutes YouTube's candidate pool and surfaces weak, low-view uploads. **However**, firing 4+ `ytsift` calls in parallel from the same IP triggers YouTube's caption throttle (`IpBlocked`).
- **Bad (diluted):** `ytsift "assembler linker loader debugger in circuit emulator logic analyzer"`
- **Bad (self-throttling):** 4–6 parallel calls at `-m 12` (48–72 caption fetches at once)
- **Good (focused & polite):** Run sequentially, or at most 2 in parallel with `-m 8`:
  ```bash
  ytsift "linker vs loader relocation" -n 3 -m 8 --json -q
  ytsift "in circuit emulator vs debugger" -n 3 -m 8 --json -q
  ```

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

## 3. When the Transcript Excerpt Isn't Enough (Progressive Escalation)

By default, `ytsift` indexes **100% of every video** in SQLite FTS5, then returns only a **~180-second / 1,800-character `excerpt`** centered on the winning `&t=<start_sec>s` timestamp to save your context window.

If that excerpt cuts off mid-explanation or doesn't answer the user's question, **escalate cheaply** (because the transcript is already cached locally, Steps 2–5 make almost no extra caption requests):

| Need | Command | Why |
| :--- | :--- | :--- |
| **More context around the same explanation** | `ytsift "<query>" -n 3 --window-sec 360 --max-chars 6000 --json -q` | Doubles the window around `&t=<sec>s` (6 minutes, up to 6,000 chars). |
| **Entire transcript of the top video(s)** | `ytsift "<query>" -n 1 --window-sec 0 --max-chars 0 --json -q` | `--window-sec 0` and `--max-chars 0` disable trimming completely. Use only for `-n 1` or `-n 2` to avoid blowing up context. |
| **Multiple distinct sections inside a long lecture** | `ytsift "<query>" -n 6 --moments 2 --json -q` | Returns up to 2 non-overlapping moments (`>= 90s` apart) per video—great for 45–90 min talks/lectures. |
| **Query videos already fetched in this session** | `ytsift "<follow-up>" -n 5 --global-cache --json -q` | Searches the **entire** local SQLite cache across past queries (sub-50ms ranking, finds cross-topic gems). |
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

## 4. Verifying Quality Before Answering the User

Before recommending videos or summarizing an excerpt to the user, check four signals in the JSON:

1. **`ranking_status` / `provisional` and `match_source`:**
   - `"ranking_status": "provisional"` (`"provisional": true`, `"pending_count" > 0`) → Some eligible candidates are still pending (e.g., due to budget, cooldown, or circuit breaker). Tell the user the ranking is provisional and offer to run `ytsift --resume` after the cooldown.
   - `"match_source": "transcript"` → Verified spoken-caption match with a grounded `&t=<start_sec>s` link.
   - `"match_source": "metadata_fallback"` → YouTube temporarily throttled live caption fetching (`IpBlocked` / network timeout / campus Wi-Fi). Ranked by Title + Description + Channel BM25 (with YouTube chapter timestamps when available). **Tell the user transparently** when a pick came from metadata fallback rather than a verified transcript.
2. **Stale / breaking-API check:**
   - Inspect `upload_timestamp` and the actual `excerpt` text for fast-moving libraries. A video with a great title can still teach a deprecated API (e.g., `get_transcript()` vs `YouTubeTranscriptApi().fetch()`). Prefer newer videos or warn the user if the transcript mentions legacy syntax.
3. **Low-view slop check:**
   - `ytsift` already applies a smooth traction penalty (`views / (views + 2500)`), which suppresses `<5k`-view keyword-stuffed AI slideshows. If every result still has very low views (`<1k`), your query is probably too long or too narrow—**simplify and re-run**.
4. **Always cite the timestamped `url`:**
   - Give the user the exact `https://www.youtube.com/watch?v=...&t=<sec>s` link from the JSON, channel name, duration, view count, and a 1-line summary grounded in the `excerpt` (never invent content outside the excerpt).

---

## 5. Reference: Flags & JSON Schema

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--json -q` | — | Pure JSON on `stdout`, silent `stderr` (recommended for agents) |
| `-n`, `--top-k` | `5` | Number of ranked results to return |
| `-m`, `--max-results` | `12` | Candidate videos to search (`10–20` recommended) |
| `--window-sec` | `180` | Excerpt window in seconds around winning timestamp (`0` = full) |
| `--max-chars` | `1800` | Max characters per `excerpt` (`0` = unlimited) |
| `--timeout` | `6.0` | Per-video transcript fetch timeout in seconds |
| `--concurrency` | `1` | Live caption fetch concurrency (enforced to `1` across processes for rate-limit safety) |
| `--fetch-gap-min` | `5.0` | Minimum uncapped gap (seconds) between consecutive live caption fetches (`YTSIFT_FETCH_GAP_MIN`) |
| `--fetch-gap-max` | `10.0` | Maximum uncapped gap (seconds) between consecutive live caption fetches (`YTSIFT_FETCH_GAP_MAX`) |
| `--fetch-all` | `False` | Queue all eligible uncached candidates up to `-m` (default `12`) instead of capping at `max(top_k + 2, 5)` (default `7`) |
| `--resume` | `False` | Resume one saved pending query from SQLite without re-searching YouTube |
| `--list-pending` | `False` | List every saved query with pending candidates (`--json` supported) |
| `--resume-all` | `False` | Resume every saved pending query sequentially, stopping immediately if cooldown trips |
| `--min-views` | `0` | Hard filter dropping videos below `N` views (e.g. `--min-views 1000`) |
| `--early-exit` | `None` | Cancel remaining slow fetches once `HITS` confident matches arrive |
| `--moments` | `1` | Max distinct timestamped moments (`>= 90s` apart) per video |
| `--rrf` | `False` | Use Reciprocal Rank Fusion ($k=60$) instead of reference-scale blend |
| `--rerank` | `False` | Apply optional local Cross-Encoder reranker on top candidates |
| `--global-cache` | `False` | Search entire local SQLite cache across past queries |
| `--all-langs` | `False` | Include non-English caption tracks and bypass `non_english_skips` cache |
| `--log-path` | `~/.cache/ytsift/events.jsonl` | Structured JSONL event log recording `time`, `video_id`, `step`, `status`, and `error` (`YTSIFT_LOG_PATH`) |

### JSON Output Schema

```json
{
  "query": "8086 microprocessor architecture BIU EU segmentation",
  "search_source": "invidious",
  "candidates_searched": 12,
  "transient_blocked_count": 0,
  "cancelled_early_count": 0,
  "pending_count": 0,
  "provisional": false,
  "ranking_status": "complete",
  "timings_sec": { "search": 0.52, "fetch": 1.15, "rank": 0.012, "total": 1.69 },
  "results": [
    {
      "video_id": "DmwOSdwzZ3E",
      "title": "8086 Microprocessor Architecture - Bharat Acharya",
      "channel": "Bharat Acharya Education",
      "url": "https://www.youtube.com/watch?v=DmwOSdwzZ3E&t=711s",
      "duration_sec": 2610,
      "views": 1613636,
      "upload_timestamp": 1529107200,
      "lang": "en",
      "match_source": "transcript",
      "start_sec": 711,
      "end_sec": 748,
      "blend_score": 0.7813,
      "bm25_score": 16.5,
      "matched_snippet": "...Bus Interface Unit [BIU] and Execution Unit [EU]...",
      "excerpt": "~180s of spoken transcript centered around t=711s..."
    }
  ]
}
```
