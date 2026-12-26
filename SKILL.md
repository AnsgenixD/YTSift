---
name: ytsift
description: Search YouTube and rank full video transcripts locally using SQLite FTS5 BM25 + view/recency traction via the `ytsift` CLI on PATH. Use whenever the user asks to find high-signal YouTube tutorials, lectures, conference talks, timestamped explanations, or grounded video excerpts—avoiding low-view clickbait/AI slop, outdated tutorials, and non-English lectures behind English titles.
---

# ytsift — Transcript-Grounded YouTube Search Skill

`ytsift` is a `$PATH` CLI tool that searches YouTube (via local Invidious or `yt-dlp`), fetches full captions concurrently, indexes overlapping chunks in a local SQLite FTS5 cache (`~/.cache/ytsift/transcripts.db`), and returns ranked, timestamped `&t=<sec>s` links plus token-budgeted transcript excerpts.

## Quick Invocation for AI Agents

Always pass `--json -q` so `stdout` is pure machine-parseable JSON and `stderr` progress logs are silenced:

```bash
ytsift "8086 stack operations push pop instructions" -n 5 --json -q
```

## Query Formulation Rules (Important)

1. **Split compound requests into focused 3–6 word queries.**
   - *Bad:* `assembler linker loader debugger in circuit emulator logic analyzer` (dilutes YouTube candidate retrieval).
   - *Good:* Run two separate calls in parallel: `ytsift "linker vs loader relocation" -n 3 --json -q` and `ytsift "in circuit emulator vs debugger" -n 3 --json -q`.
2. **Use exact technical identifiers when relevant** (e.g. `8086`, `youtube-transcript-api`, `sqlite fts5`, `asyncio.Semaphore`). `ytsift`'s Porter-stemmed FTS5 BM25 excels at exact technical terms while its view-confidence prior (`views / (views + 2500)`) filters out `<5k`-view keyword-stuffed slop.
3. **Long university lectures or multi-part talks:** Add `--moments 2` to surface up to two distinct timestamped explanations (`>= 90s` apart) from the same lecture.
4. **Tight latency budgets on large candidate pools:** Use `-m 20 --early-exit 5` to inspect up to 20 candidates concurrently and cancel slow stragglers as soon as 5 high-confidence hits arrive.

## Helpful CLI Flags

| Flag | Default | When an Agent Should Use It |
| :--- | :---: | :--- |
| `--json -q` | — | **Always** for agent parsing (`stdout` = JSON only, exit code `0` on hits / `1` on empty) |
| `-n <K>` / `--top-k <K>` | `5` | Number of ranked results to return |
| `-m <M>` / `--max-results <M>` | `12` | Candidate pool size (`12–20` is a good default; keep reasonable to avoid YouTube `IpBlocked` throttles) |
| `--window-sec <SEC>` | `180` | Transcript window (seconds) centered on the winning `&t=<sec>s` hit (`0` returns the full transcript) |
| `--max-chars <CHARS>` | `1800` | Character budget per `excerpt` (`0` = unlimited) |
| `--moments <K>` | `1` | Set `--moments 2` when searching hour-long lectures or conference talks |
| `--early-exit <HITS>` | `None` | Cancel slow remaining caption fetches once `HITS` confident matches arrive |
| `--rrf` | `False` | Use Reciprocal Rank Fusion ($k=60$) instead of reference-scale score blending |
| `--rerank` | `False` | Run local Cross-Encoder (`ms-marco-MiniLM-L6-v2`) over top candidates when PyTorch/SentenceTransformers is installed |
| `--global-cache` | `False` | Search across all previously cached transcripts in SQLite rather than only current search candidates |
| `--all-langs` | `False` | Include non-English transcripts (`hi`, `es`, etc.) when the user wants non-English videos |

## JSON Output Schema

```json
{
  "query": "8086 microprocessor architecture BIU EU segmentation",
  "search_source": "invidious",
  "candidates_searched": 12,
  "transient_blocked_count": 0,
  "cancelled_early_count": 0,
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

### Interpreting `match_source`
- `"transcript"` — Verified spoken-caption match with an exact `&t=<start_sec>s` deep link and ~180s `excerpt`.
- `"metadata_fallback"` — Used automatically if YouTube temporarily throttles live caption fetches (`IpBlocked` / campus Wi-Fi). Ranked via Title + Description + Channel BM25 (`start_sec = 0`). Note to the user when an item came from metadata fallback rather than verified transcript text.
