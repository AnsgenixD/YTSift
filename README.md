# ytsift

Sift high-signal YouTube videos from clickbait and AI slop by ranking **full spoken transcripts** locally with **SQLite FTS5 BM25 + view/recency traction**—built for both terminal users and AI agents on `$PATH`.

Instead of trusting YouTube's engagement-optimized title rankings (which frequently surface low-view AI-generated slideshow uploads, non-English lectures behind English titles, wrong processor/library versions, or tutorials teaching deprecated APIs), `ytsift` searches one or more phrasings, deduplicates candidates before fetching, fetches full video captions strictly one at a time with polite cross-process pacing, indexes overlapping timestamped chunks in a local **SQLite FTS5** database (`porter unicode61`), and returns exact `&t=<sec>s` teaching moments plus three 1-minute (`early`, `middle`, `late`) transcript samples.

---

## Why Transcript-Grounded Sifting?

| Problem with Raw YouTube Search | How `ytsift` Fixes It |
| :--- | :--- |
| **Keyword-stuffed `<5k`-view AI slop** | Smooth view-confidence prior (`views / (views + 2500)`) gates recency bonuses so brand-new 20-view uploads don't outrank proven explanations. |
| **Great videos buried by unpolished titles** *(e.g. `8086 \| Push Pop \| Bharat Acharya`)* | Scores what the speaker actually teaches inside the transcript rather than relying on SEO titles. |
| **Non-English audio behind English titles** | Structurally distinguishes native English ASR from YouTube AI auto-dubs (`en-US` + `hi`), verifies English function-word ratios, and caches non-English skips with an expiry (bypassed by `--all-langs`). |
| **60-minute talks blow up LLM context** | Indexes 100% of the video in SQLite FTS5, then returns **three 1-minute timestamped samples (`early`, `middle`, `late`)** so you can judge teaching depth across the whole lecture without stuffing 60 minutes into context. |
| **YouTube rate limits (`IpBlocked` / slow stalls)** | Enforces 1 live fetch at a time across processes with an uncapped `5–10s` gap, stops all live fetching on the first block (`15m → 30m → 60m` cooldown), suppresses fallback `yt-dlp` during blocks/cooldowns, supports `--fetch-all`, `--list-pending`, `--resume`, and `--resume-all` with `provisional` labels, preserves finished fetches on interrupt, and logs every step/hop to `~/.cache/ytsift/events.jsonl`. |

---

## Architecture

```text
Query (+ -Q phrasings + trusted channels) ──► Invidious /api/v1/search ──► fallback: yt-dlp (skipped during cooldown)
              │                                    (deduplicated before fetching)
              ▼
   Serialized Fetch (1 at a time across processes, uncapped 5–10s gap, 15m→60m first-block cooldown)
              │
              ├── Cache hit / non_en skip ──► SQLite WAL (~/.cache/ytsift/transcripts.db)
              ├── Live transcript ──────────► youtube-transcript-api v1.x ──► overlapping FTS5 chunks
              └── Transient block ──────────► Metadata BM25 fallback + pending_fetches (--resume / --resume-all)
              │
              ▼
   FTS5 Porter BM25 + Traction + Version-Mismatch Filter + Trusted-Channel Inclusion
              │
              ▼
   stdout: Ranked &t=<sec>s links + 3×1-min teaching samples (Human cards or --json)
   stderr: Timing & progress diagnostics (silenced with -q)
   events: Structured JSONL hop/step log (~/.cache/ytsift/events.jsonl)
```

---

## Installation

Requires Python 3.11+.

```bash
git clone <your-repo-url>
cd ytsift
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Expose `ytsift` globally on `$PATH` (so humans and AI agents can invoke it from any directory without activating `.venv`):

```bash
ln -sf "$(pwd)/.venv/bin/ytsift" ~/.local/bin/ytsift
```

*(Optional)* If you run a local [Invidious](https://invidious.io/) instance (defaults to `http://127.0.0.1:3000`, override via `YTSIFT_INVIDIOUS_URL`), `ytsift` uses it automatically for ~2.4× faster search and falls back seamlessly to `yt-dlp` whenever Invidious is offline.

---

## CLI Usage

### Human Terminal View

```bash
ytsift "8086 stack operations push pop instructions" -n 3
```

### AI Agent / `jq` JSON Mode (`stdout` = pure JSON, `stderr` = logs)

```bash
ytsift "8086 microprocessor architecture BIU EU segmentation" -n 3 --json -q
```

### Options Reference

| Flag | Default | Description |
| :--- | :---: | :--- |
| `-Q`, `--query` | `[]` | Additional search phrasing for the same topic (repeatable; duplicates merged before fetching) |
| `-n`, `--top-k` | `5` | Number of ranked videos/moments to return |
| `-m`, `--max-results` | `12` | Candidate search results per phrasing |
| `--sample-sec` | `60` | Duration (seconds) of each `early`, `middle`, and `late` transcript sample |
| `--trust-channel` / `--trusted-file` | `~/.config/ytsift/trusted_channels.json` | Include relevant videos from trusted channels alongside newly discovered ones (`--add-trusted`, `--remove-trusted`, `--list-trusted`) |
| `--fetch-all` | `False` | Fetch captions for all eligible candidates up to `-m` (default `12`) instead of capping live fetches at `max(top_k + 2, 5)` (`7`) |
| `--queue-only` | `False` | Search and save eligible candidates as pending without fetching any transcripts (for multi-topic syllabus queueing) |
| `--cache-only` | `False` | Rank only already-cached local SQLite transcripts — zero searches, zero fetches, zero queue changes |
| `--topic` | auto | Short topic name used when searching trusted channels (auto-derived if omitted) |
| `--resume` | `False` | Resume one saved pending query (by name, 1-based index, or newest) without re-searching YouTube |
| `--list-pending` | `False` | List every saved query with pending candidates, newest/current first (`--json` supported) |
| `--remove-pending` | `[]` | Remove an individual pending query by exact name or 1-based index (keeps cached transcripts) |
| `--resume-all` | `False` | Resume every saved pending query sequentially, stopping immediately if cooldown trips |
| `ytsift worker` | — | Slowly drain `pending_fetches` sharing lock & cooldown (`--gap-min 15 --gap-max 30 --max-per-hour 30 --once`, never initiates searches) |
| `--fetch-gap-min` | `5.0` | Minimum uncapped gap (seconds) between consecutive live caption fetches |
| `--fetch-gap-max` | `10.0` | Maximum uncapped gap (seconds) between consecutive live caption fetches |
| `--json` | `False` | Emit structured JSON to `stdout` for AI agents / shell pipes |
| `-q`, `--quiet` | `False` | Silence `stderr` progress and timing logs (JSONL event log still records) |
| `--window-sec` | `180` | Set to `0` to return the full transcript in `excerpt` instead of the 3×1-min samples |
| `--max-chars` | `3000` | Max total characters across returned samples/excerpt (`0` = uncapped) |
| `--moments` | `1` | Max distinct timestamped moments (`>=90s` apart) per video (`2` for long lectures/talks) |
| `--early-exit` | `None` | Cancel slow remaining fetches once `HITS` high-confidence matches arrive |
| `--timeout` | `6.0` | Per-video transcript fetch timeout in seconds |
| `--rrf` | `False` | Merge BM25 and metadata rankings via Reciprocal Rank Fusion ($k=60$) |
| `--rerank` | `False` | Run Stage-2 Cross-Encoder (`ms-marco-MiniLM-L6-v2`) over top candidates |
| `--global-cache` | `False` | Still runs live search/fetching while widening ranking to include older cached videos in SQLite (use `--cache-only` for pure local lookup) |
| `--all-langs` | `False` | Include non-English transcripts in FTS5 matching and bypass `non_english_skips` |
| `--log-path` | `~/.cache/ytsift/events.jsonl` | Override structured JSONL event log path (`time`, `video_id`, `step`, `status`, `error`) |

### Environment Variables

- `YTSIFT_INVIDIOUS_URL` — Local/custom Invidious base URL (default: `http://127.0.0.1:3000`).
- `YTSIFT_DB_PATH` — Override SQLite cache location (default: `~/.cache/ytsift/transcripts.db`).
- `YTSIFT_FETCH_GAP_MIN` / `YTSIFT_FETCH_GAP_MAX` — Override default uncapped `5.0`–`10.0`s gap between live caption fetches.
- `YTSIFT_NON_EN_TTL_SEC` — Override `non_english_skips` cache TTL in seconds (default: 30 days).
- `YTSIFT_TRUSTED_CHANNELS` — Override trusted-channels config file (default: `~/.config/ytsift/trusted_channels.json`, empty by default).
- `YTSIFT_LOG_PATH` — Override structured JSONL event log location (default: `~/.cache/ytsift/events.jsonl`).
- `YTSIFT_ML_PYTHON` — Python interpreter with `torch` + `sentence-transformers` for optional `--rerank` / neural benchmarks.

---

## Using `ytsift` with AI Agents (`SKILL.md` & `AGENTS.md`)

This repository ships two agent-facing markdown guides:

1. **[`SKILL.md`](SKILL.md)** — Plug-and-play agent skill (with YAML frontmatter) teaching AI assistants (Antigravity, Claude Code, Codex, Cursor, Gemini CLI) how to invoke `ytsift --json -q`, formulate focused queries, and interpret `match_source` (`transcript` vs. `metadata_fallback`).
   Register it globally for local agents in one line:
   ```bash
   mkdir -p ~/.agents/skills/ytsift && ln -sf "$(pwd)/SKILL.md" ~/.agents/skills/ytsift/SKILL.md
   ```
2. **[`AGENTS.md`](AGENTS.md)** — Repository invariants and test commands for coding agents contributing to `ytsift` itself.

---

## Pipeline Ablation Summary (`benchmarks/`)

Six retrieval/ranking architectures were benchmarked head-to-head on a 109-video / 3,182-chunk corpus (Apple Silicon Metal `mps`):

| Pipeline | Rank Latency | Key Finding |
| :--- | :---: | :--- |
| **A — Title + Description BM25** | `1–2 ms` | Fast zero-transcript fallback, but fooled by non-English audio behind English titles and produces no timestamps (`t=0s`). |
| **B / Default — Transcript BM25 + Traction / RRF** | **`11–38 ms`** | Best speed/accuracy balance for a `$PATH` CLI: exact technical matching (`8086 ≠ 8085`), deep timestamp hits, zero ML cold-start overhead. |
| **C — Dense Embeddings (`bge-small-en-v1.5`)** | `50–64 s` cold | Strongest on zero-keyword synonym queries, too slow cold-start per CLI invocation and blurs close identifiers (`8085` vs `8086`). |
| **D — BM25 → Cross-Encoder Funnel (`MiniLM`)** | `0.27–0.55 s` infer *(+model load)* | Highest top-1 precision; exposed as an opt-in `--rerank` flag. |
| **E — Timestamped Moment Ranking** | `37–44 ms` | Surfaces multiple non-overlapping sections inside long talks/lectures; exposed via `--moments K`. |
| **F — Streaming `as_completed` + Early Exit** | Cuts `11–21 s` stalls | Integrated directly into the default fetcher via `--timeout` and `--early-exit`. |

See [`benchmarks/README.md`](benchmarks/README.md) to run individual ablation scripts.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
