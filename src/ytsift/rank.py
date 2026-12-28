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
    # Common Hindi stopwords so Devanagari FTS5 queries don't match filler words
    "के", "का", "की", "में", "है", "हैं", "को", "से", "पर", "और", "यह", "एक",
    "कर", "कैसे", "क्या", "इस", "उस", "भी", "तो", "ही", "ने", "था", "थे", "थी",
    "होता", "होती", "होते", "करते", "करना",
}

# Unicode-aware word tokenizer that preserves Devanagari & Indic combining marks (matras)
# instead of splitting words at combining marks like Python's `\w+` does.
_WORD_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0900-\u097F\u0980-\u0DFF])+", re.UNICODE)

_TOPIC_FILLER_WORDS = {
    "tutorial", "lecture", "lectures", "course", "explained", "explanation", "introduction",
    "intro", "basics", "basic", "beginner", "beginners", "guide", "walkthrough", "overview",
    "operations", "operation", "instructions", "instruction", "concepts", "concept", "notes",
    "full", "complete", "detailed", "detail", "part", "series", "class", "classes", "hindi",
    "english", "hinglish", "exam", "revision", "easy", "simple", "best", "understanding",
    "understand", "learn", "learning", "working", "example", "examples", "question", "questions",
}

# Broad umbrella terms that alone never prove a video matches a specific topic.
_GENERIC_TOPIC_WORDS = _TOPIC_FILLER_WORDS | {
    "data", "structure", "structures", "dsa", "algorithm", "algorithms", "system", "systems",
    "computer", "science", "engineering", "programming", "code", "coding", "software",
    "hardware", "topic", "topics", "theory", "design", "implementation", "implement",
    "work", "works", "function", "functions", "method", "methods", "type", "types",
    "fundamental", "fundamentals", "summary", "lesson", "video", "one", "shot", "problem",
    "problems", "interview", "language", "using", "used", "use", "make", "time", "space",
    "run", "dry", "vs", "versus", "difference", "differences", "comparison", "compare",
    # Hindi umbrella terms
    "डेटा", "स्ट्रक्चर", "एल्गोरिदम", "वीडियो", "कांसेप्ट", "इंप्लीमेंटेशन",
    "ऑपरेशन", "ऑपरेशंस", "इंस्ट्रक्शन", "उदाहरण", "ट्यूटोरियल", "लेक्चर",
    "हिंदी", "इंग्लिश", "प्रोग्रामिंग", "कंप्यूटर", "सिस्टम",
}

# Cross-script English <-> Devanagari (Hindi YouTube ASR) concept equivalence groups.
# Allows English queries to match Devanagari transcripts (and vice versa) and bridges
# common Hindi ASR variants (e.g. `लिंक्ड` vs `लिंक`, `स्टैक` vs `स्टेक`).
_CROSS_SCRIPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("stack", "stacks", "स्टैक", "स्टेक"),
    ("queue", "queues", "क्यू", "क्यूज"),
    ("linked", "link", "लिंक्ड", "लिंक"),
    ("list", "lists", "लिस्ट"),
    ("circular", "सर्कुलर"),
    ("singly", "single", "सिंगल", "सिंगली"),
    ("doubly", "double", "डबल", "डबली"),
    ("array", "arrays", "एरे", "ऐरे", "अरे"),
    ("tree", "trees", "ट्री"),
    ("binary", "बाइनरी"),
    ("graph", "graphs", "ग्राफ"),
    ("heap", "heaps", "हीप"),
    ("hash", "hashing", "हैश", "हैशिंग"),
    ("node", "nodes", "नोड", "नोड्स"),
    ("pointer", "pointers", "पॉइंटर", "पॉइंटर्स"),
    ("push", "पुश"),
    ("pop", "पॉप"),
    ("insert", "insertion", "इंसर्ट", "इंसर्शन"),
    ("delete", "deletion", "डिलीट", "डिलीशन"),
    ("search", "searching", "सर्च", "सर्चिंग"),
    ("sort", "sorting", "सॉर्ट", "सॉर्टिंग"),
    ("recursion", "recursive", "रिकर्शन"),
    ("interrupt", "interrupts", "इंटरप्ट", "इंटरप्ट्स"),
    ("register", "registers", "रजिस्टर", "रजिस्टर्स"),
    ("segment", "segmentation", "सेगमेंट", "सेगमेंटेशन"),
    ("memory", "मेमोरी"),
    ("microprocessor", "माइक्रोप्रोसेसर"),
    ("microcontroller", "माइक्रोकंट्रोलर"),
    ("timer", "timers", "टाइमर", "टाइमर्स"),
    ("counter", "counters", "काउंटर", "काउंटर्स"),
    ("serial", "सीरियल"),
    ("paging", "पेजिंग"),
    ("cache", "कैश"),
    ("process", "processes", "प्रोसेस"),
    ("thread", "threads", "थ्रेड"),
    ("deadlock", "डेडलॉक"),
    ("database", "डेटाबेस"),
    ("normalization", "नॉर्मलाइजेशन"),
)

_TOKEN_TO_CROSS_GROUP: dict[str, set[str]] = {}
for _grp in _CROSS_SCRIPT_GROUPS:
    _gset = set(_grp)
    for _term in _grp:
        _TOKEN_TO_CROSS_GROUP[_term] = _gset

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

_COMPARISON_RE = re.compile(
    r"\b(?:vs\.?|versus|compar(?:e|ed|ing|ison)|differen(?:ce|ces|t)|migrat(?:e|ed|ing|ion)|upgrad(?:e|ed|ing))\b",
    re.IGNORECASE,
)
_UNIT_OR_ORDINAL_RE = re.compile(
    r"^\d+(?:st|nd|rd|th|bit|bits|b|kb|mb|gb|tb|hz|khz|mhz|ghz|ms|s|sec|secs|min|mins|hr|hrs|p|k|x|d|m)$",
    re.IGNORECASE,
)
_VERSION_SEQUENCE_WORDS = {
    "part", "lecture", "lec", "module", "mod", "unit", "chapter", "ch", "episode", "ep",
    "lesson", "class", "session", "day", "week", "step", "stage", "phase", "level", "grade",
    "top", "best", "first", "last", "in", "for", "of", "with", "and", "or", "to", "by", "at",
    "from", "vs", "versus", "no", "num", "number", "video", "vid", "tutorial", "tut", "demo",
    "example", "ex", "problem", "q", "question", "set", "lab", "exp", "experiment", "sec",
    "min", "mins", "hour", "hours", "minute", "minutes", "year", "years", "bit", "bits",
    "byte", "bytes", "pin", "pins", "mode", "modes", "flag", "flags", "port", "ports",
    "register", "registers", "address", "memory", "stack", "page", "line", "segment",
    "offset", "word", "code", "size", "length", "base", "limit", "index", "count", "time",
    "point", "case", "type", "rule", "method", "way", "ways", "thing", "things", "tip", "tips",
}
_NAMED_VER_RE = re.compile(r"\b([a-z][a-z+#.-]{1,16})[\s/]+v?(\d+(?:\.\d+)*)\b", re.IGNORECASE)
_ALNUM_MODEL_RE = re.compile(r"\b([a-z]{1,10}\d+[a-z0-9]*|\d+[a-z]{1,6})\b", re.IGNORECASE)
_PURE_MODEL_NUM_RE = re.compile(r"\b(\d{3,5})\b")
_MODEL_SPLIT_RE = re.compile(r"^([a-z]*)(\d+)", re.IGNORECASE)


def _is_year_token(num_str: str) -> bool:
    return len(num_str) == 4 and num_str.isdigit() and 1990 <= int(num_str) <= 2039


def extract_version_identifiers(text: str) -> tuple[set[str], dict[str, set[str]]]:
    """Extract `(model_ids, named_versions)` from text structurally.

    - `model_ids`: processor/chip/alphanumeric identifiers (e.g. `8086`, `8085`, `8051`,
      `arm7`, `esp32`, `ipv6`, `fts5`, `http3`, `v2`), ignoring calendar years & units.
    - `named_versions`: `{family: {ver, ...}}` (e.g. `{"python": {"3"}, "vue": {"3"}, "tls": {"1.3"}}`).
    """
    if not text:
        return set(), {}
    models: set[str] = set()
    named: dict[str, set[str]] = {}

    for m in _NAMED_VER_RE.finditer(text):
        fam = m.group(1).lower().strip(".-")
        ver = m.group(2)
        if not fam or fam in _VERSION_SEQUENCE_WORDS or _is_year_token(ver):
            continue
        named.setdefault(fam, set()).add(ver)

    for m in _PURE_MODEL_NUM_RE.finditer(text):
        num = m.group(1)
        if not _is_year_token(num):
            models.add(num)

    for m in _ALNUM_MODEL_RE.finditer(text):
        tok = m.group(1).lower()
        if _UNIT_OR_ORDINAL_RE.match(tok):
            continue
        if tok.startswith("0x"):
            continue
        models.add(tok)

    return models, named


def _versions_compatible(q_ver: str, cand_ver: str) -> bool:
    return (
        q_ver == cand_ver
        or cand_ver.startswith(q_ver + ".")
        or q_ver.startswith(cand_ver + ".")
    )


def _models_compatible(q_id: str, cand_id: str) -> bool:
    if q_id == cand_id:
        return True
    mq = _MODEL_SPLIT_RE.match(q_id)
    mc = _MODEL_SPLIT_RE.match(cand_id)
    if mq and mc:
        # e.g., `arm7` matches `arm7tdmi`, `8051` matches `8051mc`
        return mq.group(1) == mc.group(1) and mq.group(2) == mc.group(2)
    return False


def _models_compete(q_id: str, cand_id: str, *, in_title: bool) -> bool:
    if _models_compatible(q_id, cand_id):
        return False
    mq = _MODEL_SPLIT_RE.match(q_id)
    mc = _MODEL_SPLIT_RE.match(cand_id)
    if not (mq and mc):
        return False
    p_q, n_q = mq.group(1), mq.group(2)
    p_c, n_c = mc.group(1), mc.group(2)
    # Same non-empty alphanumeric prefix with different version/model number (arm7 vs arm9, esp32 vs esp8266, ipv4 vs ipv6)
    if p_q and p_q == p_c and n_q != n_c:
        return True
    # Pure numeric processor/chip models (8086 vs 8085, 8086 vs 8051, 8086 vs 6502)
    if not p_q and not p_c and n_q != n_c:
        if in_title:
            return True
        # In transcript body, require same digit width & leading digit (e.g. 8086 vs 8085/8051)
        # so arbitrary worked-example memory values (e.g. 2050, 1000) never false-trigger
        return len(n_q) == len(n_c) and n_q[0] == n_c[0]
    return False


def is_version_mismatch(
    query: str,
    title: str,
    transcript_text: str = "",
    description: str = "",
) -> bool:
    """Return True if a video targets a different processor/model/version than `query`,
    unless it is a comparison covering the requested target."""
    q_models, q_named = extract_version_identifiers(query)
    if not q_models and not q_named:
        return False

    t_models, t_named = extract_version_identifiers(title)
    body_text = f"{title} {description} {transcript_text}"
    b_models, b_named = extract_version_identifiers(body_text)

    # Check if the video explicitly matches requested identifiers in title or body
    title_matches_model = any(_models_compatible(q, c) for q in q_models for c in t_models)
    body_matches_model = any(_models_compatible(q, c) for q in q_models for c in b_models)

    q_is_comparison = bool(_COMPARISON_RE.search(query))
    t_is_comparison = bool(_COMPARISON_RE.search(title))

    # 1. Named version pairs (e.g. Python 3 vs Python 2, Vue 3 vs Vue 2, TLS 1.3 vs TLS 1.2)
    for fam, q_vers in q_named.items():
        t_vers = t_named.get(fam, set())
        b_vers = b_named.get(fam, set())
        t_has_match = any(_versions_compatible(qv, cv) for qv in q_vers for cv in t_vers)
        b_has_match = any(_versions_compatible(qv, cv) for qv in q_vers for cv in b_vers)
        if t_vers and not t_has_match:
            if (q_is_comparison or t_is_comparison) and b_has_match:
                continue
            return True
        if not t_vers and b_vers and not b_has_match:
            if (q_is_comparison or t_is_comparison) and b_has_match:
                continue
            return True

    # 2. Processor / chip / alphanumeric model IDs (e.g. 8086 vs 8085, ESP32 vs ESP8266, ARM7 vs ARM9)
    if q_models and not title_matches_model:
        # Title names a competing processor/model (e.g. "Stack in 8085 Microprocessor" for an 8086 query)
        title_competes = any(_models_compete(q, c, in_title=True) for q in q_models for c in t_models)
        if title_competes:
            if (q_is_comparison or t_is_comparison) and body_matches_model:
                return False
            return True

        # Generic title without model ID, while transcript talks about a competing model >= 2 times and never the requested one
        if not t_models and transcript_text and not body_matches_model:
            body_l = transcript_text.lower()
            for q in q_models:
                for c in b_models:
                    if _models_compete(q, c, in_title=False):
                        if len(re.findall(rf"\b{re.escape(c)}\b", body_l)) >= 2:
                            return True

    return False


def query_tokens(query: str) -> list[str]:
    all_tokens = list(dict.fromkeys(_WORD_TOKEN_RE.findall((query or "").lower())))
    tokens = [t for t in all_tokens if len(t) > 1 and t not in STOPWORDS]
    return tokens or all_tokens


def short_topic_query(query: str, max_terms: int = 3) -> str:
    """Derive a concise 2-3 word topic name for targeted trusted-channel searches.

    Preserves processor/version identifiers first and drops verbose filler words
    (`tutorial`, `explained`, `operations`, `instructions`, etc.) so YouTube channel
    searches aren't over-constrained.
    """
    toks = query_tokens(query)
    if not toks:
        return (query or "").strip()
    q_models, _ = extract_version_identifiers(query)
    priority: list[str] = []
    core: list[str] = []
    for t in toks:
        if t in q_models or any(_models_compatible(m, t) for m in q_models):
            priority.append(t)
        elif t not in _TOPIC_FILLER_WORDS:
            core.append(t)
    chosen = (priority + core)[: max(1, max_terms)]
    if not chosen:
        chosen = toks[: max(1, max_terms)]
    return " ".join(chosen)


def expand_cross_script_tokens(tokens: list[str]) -> list[str]:
    """Expand English/Devanagari tokens with their cross-script ASR equivalents."""
    expanded: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        if t not in seen:
            seen.add(t)
            expanded.append(t)
        grp = _TOKEN_TO_CROSS_GROUP.get(t)
        if grp:
            for alt in sorted(grp):
                if alt not in seen:
                    seen.add(alt)
                    expanded.append(alt)
    return expanded


def _extract_topic_groups(query: str) -> tuple[list[set[str]], bool]:
    """Return `(concept_groups, had_specific_terms)` for topic relevance filtering."""
    tokens = query_tokens(query)
    if not tokens:
        return [], False
    specific = [t for t in tokens if t not in _GENERIC_TOPIC_WORDS]
    had_specific = bool(specific)
    chosen = specific if had_specific else tokens

    groups: list[set[str]] = []
    for t in chosen:
        g = set(_TOKEN_TO_CROSS_GROUP.get(t, {t}))
        g.add(t)
        merged = False
        for existing in groups:
            if existing & g:
                existing.update(g)
                merged = True
                break
        if not merged:
            groups.append(g)
    return groups, had_specific


def _alias_count(alias: str, token_counts: dict[str, int]) -> int:
    total = token_counts.get(alias, 0)
    if total > 0:
        return total
    # Simple Latin stem/plural tolerance (e.g. `interrupt` <-> `interrupts`, `linked` <-> `link`)
    if alias.isascii() and len(alias) >= 4:
        for tok, cnt in token_counts.items():
            if tok.startswith(alias) or (len(tok) >= 4 and alias.startswith(tok) and abs(len(tok) - len(alias)) <= 2):
                total += cnt
    return total


def passes_topic_relevance(
    query: str,
    title: str,
    transcript_text: str = "",
    matched_snippet: str = "",
) -> bool:
    """Reject weak matches that only hit generic words (e.g. 'data' or 'structure').

    Supports cross-script English <-> Devanagari Hindi matching so Hindi lectures
    (e.g. 'सर्कुलर क्यू', 'लिंक लिस्ट') pass on English or Hindi topic queries.
    """
    groups, had_specific = _extract_topic_groups(query)
    if not groups:
        return True

    title_counts: dict[str, int] = {}
    for tok in _WORD_TOKEN_RE.findall((title or "").lower()):
        title_counts[tok] = title_counts.get(tok, 0) + 1

    body_counts: dict[str, int] = dict(title_counts)
    for tok in _WORD_TOKEN_RE.findall(f"{matched_snippet or ''} {transcript_text or ''}".lower()):
        body_counts[tok] = body_counts.get(tok, 0) + 1

    matched_groups = 0
    strong_title_and_body = False
    max_single_body_hits = 0

    for g in groups:
        t_hits = sum(_alias_count(a, title_counts) for a in g)
        b_hits = sum(_alias_count(a, body_counts) for a in g)
        if b_hits > 0:
            matched_groups += 1
            max_single_body_hits = max(max_single_body_hits, b_hits)
            if t_hits > 0 and (b_hits - t_hits) >= 4:
                strong_title_and_body = True

    if matched_groups == 0:
        return False

    if not had_specific:
        # Query had only generic terms (e.g. "data structures"): require >=2 distinct terms
        return matched_groups >= min(2, len(groups))

    if len(groups) == 1:
        # Single specific term: require either title match or >=2 body mentions
        g0 = groups[0]
        t_hits = sum(_alias_count(a, title_counts) for a in g0)
        return t_hits > 0 or max_single_body_hits >= 2

    if len(groups) == 2:
        # Tight 2-term topic (e.g. "linked list", "circular queue"): require BOTH meaningful concepts
        return matched_groups >= 2

    # 3+ specific concepts (e.g. multi-phrasing or "stack queue linked list"):
    # require >=2 distinct specific concepts, OR 1 concept strongly in title + >=4 transcript mentions
    return matched_groups >= 2 or strong_title_and_body


def build_fts5_or_query(query: str, expand_hindi: bool = False) -> str:
    tokens = query_tokens(query)
    if not tokens:
        return ""
    if expand_hindi:
        tokens = expand_cross_script_tokens(tokens)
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
    expand_hindi = lang != "en"
    fts_query = build_fts5_or_query(query, expand_hindi=expand_hindi)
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
            t.channel,
            t.duration,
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
        results = [dict(r) for r in rows]

        # When non-English transcripts are included (`--all-langs`), run a dedicated
        # non-English FTS5 pass so abundant English chunks cannot crowd Hindi/Devanagari
        # chunks out of the `LIMIT` window, then fall back to English-title matching for
        # any remaining non-English videos whose terms aren't in the cross-script glossary.
        if expand_hindi:
            if lang is None:
                hi_where = [
                    "transcript_chunks MATCH ?",
                    "c.lang NOT LIKE 'en%'",
                    "c.lang NOT LIKE 'sub:en%'",
                    "c.lang NOT LIKE 'dub:en%'",
                ]
                hi_params: list[object] = [fts_query]
                if video_ids:
                    placeholders = ",".join("?" for _ in video_ids)
                    hi_where.append(f"c.video_id IN ({placeholders})")
                    hi_params.extend(video_ids)
                hi_params.append(max(limit * 4, 1000))
                hi_sql = f"""
                    SELECT
                        c.video_id,
                        c.lang,
                        t.title,
                        t.channel,
                        t.duration,
                        t.views,
                        t.timestamp,
                        c.start_sec,
                        c.end_sec,
                        -bm25(transcript_chunks) AS bm25_score,
                        snippet(transcript_chunks, 0, '[', ']', '...', 14) AS matched_snippet
                    FROM transcript_chunks AS c
                    JOIN transcripts AS t ON t.video_id = c.video_id
                    WHERE {" AND ".join(hi_where)}
                    ORDER BY bm25(transcript_chunks) ASC
                    LIMIT ?
                """
                try:
                    hi_rows = conn.execute(hi_sql, hi_params).fetchall()
                    existing_keys = {(r["video_id"], r["start_sec"]) for r in results}
                    for hr in hi_rows:
                        d = dict(hr)
                        if (d["video_id"], d["start_sec"]) not in existing_keys:
                            results.append(d)
                            existing_keys.add((d["video_id"], d["start_sec"]))
                except sqlite3.OperationalError:
                    pass

            seen_vids = {r["video_id"] for r in results}
            t_where = ["t.lang != 'en'", "t.lang != 'none'", "t.transcript_json IS NOT NULL", "length(t.transcript_json) > 2"]
            t_params: list[object] = []
            if lang is not None:
                t_where.append("t.lang LIKE ?")
                t_params.append(f"{lang}%")
            if video_ids:
                placeholders = ",".join("?" for _ in video_ids)
                t_where.append(f"t.video_id IN ({placeholders})")
                t_params.extend(video_ids)
            title_rows = conn.execute(
                f"SELECT video_id, lang, title, channel, duration, views, timestamp FROM transcripts AS t WHERE {' AND '.join(t_where)}",
                t_params,
            ).fetchall()
            groups, _ = _extract_topic_groups(query)
            for tr in title_rows:
                vid = tr["video_id"]
                if vid in seen_vids or not groups:
                    continue
                t_counts: dict[str, int] = {}
                for tok in _WORD_TOKEN_RE.findall((tr["title"] or "").lower()):
                    t_counts[tok] = t_counts.get(tok, 0) + 1
                t_hits = sum(1 for g in groups if any(_alias_count(a, t_counts) > 0 for a in g))
                if t_hits >= min(2, len(groups)):
                    first_ch = conn.execute(
                        "SELECT start_sec, end_sec, substr(transcript, 1, 180) FROM transcript_chunks WHERE video_id = ? LIMIT 1",
                        (vid,),
                    ).fetchone()
                    results.append(
                        {
                            "video_id": vid,
                            "lang": tr["lang"],
                            "title": tr["title"],
                            "channel": tr["channel"],
                            "duration": tr["duration"],
                            "views": tr["views"],
                            "timestamp": tr["timestamp"],
                            "start_sec": float(first_ch[0]) if first_ch else 0.0,
                            "end_sec": float(first_ch[1]) if first_ch else 0.0,
                            "bm25_score": 6.0 * (t_hits / len(groups)),
                            "matched_snippet": str(first_ch[2]) if first_ch else (tr["title"] or ""),
                        }
                    )
                    seen_vids.add(vid)
    return results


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
    def _rerank_text(item: dict) -> str:
        if item.get("excerpt"):
            return str(item["excerpt"])
        samples = item.get("samples") or []
        if samples:
            return " ".join(str(s.get("text") or "") for s in samples).strip()
        return str(item.get("matched_snippet") or "")

    payload = {
        "model": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "query": query,
        "items": [
            {"title": c.get("title") or "", "excerpt": _rerank_text(c)}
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
