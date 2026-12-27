"""FTS5 search, spoken-language filtering, traction-weighted BM25 / RRF, and optional reranking."""
from __future__ import annotations

from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

from .cache import DB_PATH
from .fetch import log

ML_PYTHON = Path(os.environ.get("YTSIFT_ML_PYTHON", str(Path.home() / "miniforge3" / "bin" / "python")))

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "be", "it", "this", "that", "what", "whats", "how", "why", "do", "does",
    "i", "me", "my", "you", "s", "about", "video", "videos", "explain", "explained",
}

# Closed ISO-639 language-name set (used purely as a pre-fetch/metadata optimization
# when the user's query did not ask for that language — never ad-hoc phrase blacklists).
_ISO_NON_EN_LANGS = {
    "hindi", "hinglish", "urdu", "tamil", "tanglish", "telugu", "bengali", "bangla",
    "malayalam", "kannada", "marathi", "gujarati", "punjabi", "odia", "assamese",
    "español", "espanol", "deutsch", "français", "francais", "português", "portugues",
}

_ISO_LANG_TOKEN_RE = re.compile(
    r"(?:^|[\s#/|(\[\-_:,])("
    + "|".join(sorted(_ISO_NON_EN_LANGS))
    + r")(?=$|[\s#/|)\]\-_.,:!])",
    re.IGNORECASE,
)

# Non-Latin Unicode scripts in a video title structurally indicate non-English language.
_NON_LATIN_SCRIPT_RE = re.compile(r"[\u0900-\u0DFF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")

# Top ~75 English grammatical function words (Zipf's Law backbone).
# In genuine spoken English lectures these make up ~31-55% of all tokens;
# garbled ASR over non-English audio or Romanized non-English drops well below 18%.
_ENGLISH_FUNCTION_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for",
    "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by",
    "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one",
    "all", "would", "there", "their", "what", "so", "up", "out", "if", "about",
    "who", "get", "which", "go", "me", "is", "are", "was", "were", "been", "has",
    "can", "here", "now", "then", "into", "when", "these", "those", "our", "your",
    "them", "also", "just", "like", "how", "more", "very", "because", "only",
}


def query_tokens(query: str) -> list[str]:
    all_tokens = re.findall(r"\w+", query.lower(), flags=re.UNICODE)
    tokens = [t for t in all_tokens if len(t) > 1 and t not in STOPWORDS]
    return tokens or all_tokens


def build_fts5_or_query(query: str) -> str:
    tokens = query_tokens(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens)


_build_fts5_or_query = build_fts5_or_query


def is_spoken_english_text(
    snippets: list[dict],
    min_tokens: int = 35,
    min_latin_ratio: float = 0.75,
    min_function_ratio: float = 0.18,
) -> bool:
    """Linguistic check via Zipfian English function-word density & Latin script ratio.

    Catches videos where YouTube's ASR mis-tags non-English speech as `en` (producing
    garbled phonetics or Romanized non-English) without any word blocklists.
    """
    text = " ".join((s.get("text") or "") for s in snippets[:120]).lower()
    all_toks = re.findall(r"\w+", text, flags=re.UNICODE)
    if len(all_toks) < min_tokens:
        return True  # Too short to judge statistically
    latin_words = re.findall(r"[a-z]+", text)
    if (len(latin_words) / len(all_toks)) < min_latin_ratio:
        return False
    fn_hits = sum(1 for w in latin_words if w in _ENGLISH_FUNCTION_WORDS)
    return (fn_hits / len(all_toks)) >= min_function_ratio


def looks_non_english_spoken(
    title: str = "",
    description: str = "",
    channel: str = "",
    query: str = "",
) -> bool:
    """Structural non-English signal check using Unicode script & closed ISO-639 tags.

    Note: The primary defense against Hindi/non-English lectures with English captions
    is structural YouTube track detection in `fetch.py` (`en-US` auto-dub vs native `en`)
    plus `is_spoken_english_text()`. This metadata check avoids wasting live caption calls
    on explicitly non-English titles/scripts (unless the query asks for that language).
    """
    q_lower = (query or "").lower()
    title_str = title or ""
    if _NON_LATIN_SCRIPT_RE.search(title_str):
        return True

    for text in (title_str, (description or "")[:250], channel or ""):
        if not text:
            continue
        for m in _ISO_LANG_TOKEN_RE.finditer(text):
            if m.group(1).lower() not in q_lower:
                return True
    return False


def search_transcript_chunks(
    query: str,
    limit: int = 200,
    db_path: str = DB_PATH,
    lang: str | None = "en",
    video_ids: list[str] | None = None,
) -> list[dict]:
    fts_query = build_fts5_or_query(query)
    if not fts_query:
        return []

    where_clauses = ["transcript_chunks MATCH ?"]
    params: list[object] = [fts_query]

    if lang == "en":
        # Structural filter: genuine native/manual English is normalized to exact `en`.
        # Regional auto-generated dubs (`en-US` over Hindi/Spanish audio) are excluded!
        where_clauses.append("c.lang = ?")
        params.append("en")
    elif lang is not None:
        where_clauses.append("c.lang LIKE ?")
        params.append(f"{lang}%")

    if video_ids:
        placeholders = ",".join("?" for _ in video_ids)
        where_clauses.append(f"c.video_id IN ({placeholders})")
        params.extend(video_ids)

    params.append(limit)
    sql = f"""
        SELECT
            c.video_id,
            c.lang,
            t.title,
            t.views,
            t.timestamp,
            c.start_sec,
            c.end_sec,
            -bm25(transcript_chunks) AS bm25_score,
            snippet(transcript_chunks, 0, '[', ']', '...', 14) AS matched_snippet
        FROM transcript_chunks AS c
        JOIN transcripts AS t ON t.video_id = c.video_id
        WHERE {" AND ".join(where_clauses)}
        ORDER BY bm25(transcript_chunks) ASC
        LIMIT ?
    """
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            print(f"FTS5 search error: {exc}", file=sys.stderr)
            return []
    return [dict(r) for r in rows]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def score_blend_results(
    results: list[dict],
    weights: tuple[float, float, float] = (0.60, 0.25, 0.15),
    bm25_cap: float = 10.0,
    vpd_cap: float = 5000.0,
    recency_tau_days: float = 365.0,
    missing_ts_recency: float = 0.3,
    view_prior: float = 2500.0,
    low_view_floor: float = 0.2,
    now_ts: float | None = None,
) -> list[dict]:
    """Blend BM25, log views/day, and traction-gated recency with low-view dampening."""
    if not results:
        return []

    w_bm25, w_vpd, w_rec = weights
    now = time.time() if now_ts is None else now_ts
    log_vpd_cap = math.log1p(max(1e-9, vpd_cap))
    tau = max(1.0, recency_tau_days)
    prior = max(0.0, view_prior)
    floor = _clamp01(low_view_floor)

    max_raw_bm25 = max((max(0.0, float(r.get("bm25_score") or 0.0)) for r in results), default=0.0)
    effective_bm25_cap = max(1e-9, bm25_cap, max_raw_bm25)

    scored = []
    for r in results:
        raw_bm25 = max(0.0, float(r.get("bm25_score") or 0.0))
        views = max(0, int(r.get("views") or 0))
        ts = r.get("timestamp")

        if ts:
            age_days = max(1.0, (now - float(ts)) / 86400.0)
            vpd = views / age_days
            rec_norm = _clamp01(math.exp(-age_days / tau))
        else:
            vpd = views / 365.0
            rec_norm = _clamp01(missing_ts_recency)

        view_conf = 1.0 if prior == 0.0 else (views / (views + prior))
        rec_effective = rec_norm * view_conf
        bm25_norm = _clamp01(raw_bm25 / effective_bm25_cap)
        vpd_norm = _clamp01(math.log1p(vpd) / log_vpd_cap)

        raw_blend = (w_bm25 * bm25_norm) + (w_vpd * vpd_norm) + (w_rec * rec_effective)
        traction_mult = floor + (1.0 - floor) * view_conf

        item = dict(r)
        item["bm25_norm"] = bm25_norm
        item["vpd_norm"] = vpd_norm
        item["recency_norm"] = rec_effective
        item["view_conf"] = view_conf
        item["blend_score"] = raw_blend * traction_mult
        scored.append(item)

    scored.sort(key=lambda x: x["blend_score"], reverse=True)
    return scored


def score_rrf_results(results: list[dict], view_prior: float = 2500.0, rrf_k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion over BM25 rank + traction-metadata rank."""
    if not results:
        return []
    now = time.time()
    by_bm25 = sorted(results, key=lambda r: float(r.get("bm25_score") or 0.0), reverse=True)
    bm25_rank = {r["video_id"]: i for i, r in enumerate(by_bm25, 1)}

    def meta_score(r: dict) -> float:
        views = max(0, int(r.get("views") or 0))
        conf = views / (views + view_prior) if view_prior > 0 else 1.0
        ts = r.get("timestamp")
        age_days = max(1.0, (now - float(ts)) / 86400.0) if ts else 365.0
        rec = math.exp(-age_days / 365.0) if ts else 0.3
        return conf * (0.65 * math.log1p(views / age_days) + 0.35 * rec * 5.0)

    by_meta = sorted(results, key=meta_score, reverse=True)
    meta_rank = {r["video_id"]: i for i, r in enumerate(by_meta, 1)}
    max_rrf = 1.0 / (rrf_k + 1)

    scored = []
    for r in results:
        vid = r["video_id"]
        rrf = (0.65 / (rrf_k + bm25_rank[vid])) + (0.35 / (rrf_k + meta_rank[vid]))
        item = dict(r)
        item["blend_score"] = rrf / max_rrf
        scored.append(item)
    scored.sort(key=lambda x: x["blend_score"], reverse=True)
    return scored


def select_distinct_moments(
    chunks: list[dict],
    max_per_video: int = 1,
    min_gap_sec: float = 90.0,
) -> list[dict]:
    """Keep up to `max_per_video` non-overlapping moments per video (1 = best chunk per video)."""
    sorted_chunks = sorted(chunks, key=lambda c: float(c.get("bm25_score") or 0.0), reverse=True)
    chosen_by_vid: dict[str, list[dict]] = {}
    selected: list[dict] = []
    for ch in sorted_chunks:
        vid = ch["video_id"]
        prev = chosen_by_vid.get(vid, [])
        if len(prev) >= max_per_video:
            continue
        start = float(ch.get("start_sec") or 0.0)
        if any(abs(start - float(p.get("start_sec") or 0.0)) < min_gap_sec for p in prev):
            continue
        prev.append(ch)
        chosen_by_vid[vid] = prev
        selected.append(ch)
    return selected


def group_chunks_by_video(chunks: list[dict]) -> list[dict]:
    return select_distinct_moments(chunks, max_per_video=1)


def rank_videos(
    query: str,
    videos: list[dict] | None = None,
    scope_to_search: bool = True,
    lang: str | None = "en",
    min_views: int = 0,
    limit: int = 200,
    db_path: str = DB_PATH,
) -> list[dict]:
    video_ids = [v["id"] for v in videos] if (scope_to_search and videos is not None) else None
    if scope_to_search and videos is not None and not video_ids:
        return []
    raw_hits = search_transcript_chunks(query, limit=limit, db_path=db_path, lang=lang, video_ids=video_ids)
    hits = group_chunks_by_video(raw_hits)
    if min_views > 0:
        hits = [h for h in hits if (h.get("views") or 0) >= min_views]
    return score_blend_results(hits)


def apply_optional_reranker(query: str, candidates: list[dict], quiet: bool = False) -> list[dict]:
    """Optional Stage-2 Cross-Encoder reranker (`--rerank`) using local cached weights."""
    if not candidates or not ML_PYTHON.exists():
        return candidates

    worker = """
import json, math, sys, torch
from sentence_transformers import CrossEncoder
payload = json.loads(sys.stdin.read())
device = "mps" if torch.backends.mps.is_available() else "cpu"
try:
    model = CrossEncoder(payload["model"], device=device, local_files_only=True)
except Exception:
    model = CrossEncoder(payload["model"], device=device)
pairs = [(payload["query"], f"{it['title']}. {it['excerpt'][:1600]}") for it in payload["items"]]
logits = model.predict(pairs, show_progress_bar=False)
probs = [1.0 / (1.0 + math.exp(-float(s))) for s in logits]
print(json.dumps(probs))
"""
    payload = {
        "model": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "query": query,
        "items": [
            {"title": c.get("title") or "", "excerpt": c.get("excerpt") or c.get("matched_snippet") or ""}
            for c in candidates
        ],
    }
    t0 = time.perf_counter()
    proc = subprocess.run([str(ML_PYTHON), "-c", worker], input=json.dumps(payload), text=True, capture_output=True)
    if proc.returncode != 0:
        log(f"Reranker skipped ({proc.stderr.strip().splitlines()[-1] if proc.stderr else 'error'})", quiet=quiet)
        return candidates

    probs = json.loads(proc.stdout.strip().splitlines()[-1])
    log(f"Cross-encoder reranked {len(candidates)} items in {time.perf_counter() - t0:.2f}s", quiet=quiet)
    out = []
    for c, prob in zip(candidates, probs):
        item = dict(c)
        item["rerank_prob"] = round(float(prob), 4)
        item["blend_score"] = 0.70 * float(prob) + 0.30 * float(c["blend_score"])
        out.append(item)
    out.sort(key=lambda x: x["blend_score"], reverse=True)
    return out
