"""Pipeline C — Dense Embeddings Cosine Similarity over Transcript Chunks.

Why this exists:
- BM25 only matches overlapping words/stems ("paging" != "address translation").
- Dense bi-encoder embeddings map both query and transcript chunks into vectors so
  semantically equivalent explanations match even with completely different wording.

Hugging Face Model Tiers (runs on Apple Silicon Metal `mps` via miniforge3 Python 3.13):
- `fast`     (~130 MB): `BAAI/bge-small-en-v1.5`              (very fast, 384-dim)
- `balanced` (~305 MB): `Snowflake/snowflake-arctic-embed-m-v2.0`
- `quality`  (~1.2 GB): `Qwen/Qwen3-Embedding-0.6B`           (top MTEB small-class)
"""
from __future__ import annotations

from contextlib import closing
import sqlite3
import time

from _shared import (
    build_arg_parser,
    ensure_fetched_videos,
    load_core,
    print_report,
    run_in_ml_python,
)

EMBED_MODELS = {
    "fast": "BAAI/bge-small-en-v1.5",
    "balanced": "Snowflake/snowflake-arctic-embed-m-v2.0",
    "quality": "Qwen/Qwen3-Embedding-0.6B",
}

_EMBED_WORKER = """
import time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

device = "mps" if torch.backends.mps.is_available() else "cpu"
t_load0 = time.perf_counter()
model = SentenceTransformer(PAYLOAD["model_id"], device=device)
load_sec = time.perf_counter() - t_load0

t_enc0 = time.perf_counter()
texts = [c["text"] for c in PAYLOAD["chunks"]]
query = PAYLOAD["query"]
# BGE models benefit from their retrieval query prefix
q_text = f"Represent this sentence for searching relevant passages: {query}" if "bge-" in PAYLOAD["model_id"].lower() else query

q_vec = model.encode([q_text], normalize_embeddings=True, convert_to_numpy=True)[0]
c_vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
sims = (c_vecs @ q_vec).tolist()
encode_sec = time.perf_counter() - t_enc0

RESULT = {
    "device": device,
    "load_sec": load_sec,
    "encode_sec": encode_sec,
    "scores": sims,
}
"""


def _load_english_chunks_for_videos(db_path: str, video_ids: list[str]) -> list[dict]:
    if not video_ids:
        return []
    placeholders = ",".join("?" for _ in video_ids)
    sql = f"""
        SELECT
            c.video_id,
            c.transcript AS text,
            c.start_sec,
            c.end_sec,
            t.title,
            t.views,
            t.timestamp
        FROM transcript_chunks AS c
        JOIN transcripts AS t ON t.video_id = c.video_id
        WHERE c.lang LIKE 'en%' AND c.video_id IN ({placeholders})
    """
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, video_ids).fetchall()]


def run_pipeline(
    query: str,
    max_results: int = 15,
    tier: str = "fast",
    view_prior: float = 2500.0,
) -> dict:
    Code = load_core()
    model_id = EMBED_MODELS[tier]
    t_total = time.perf_counter()

    # 1. Fetch/cache transcripts
    t0 = time.perf_counter()
    videos = ensure_fetched_videos(query, max_results=max_results)
    fetch_sec = time.perf_counter() - t0

    # 2. Load chunks & compute cosine similarity on Apple Silicon MPS
    t1 = time.perf_counter()
    chunks = _load_english_chunks_for_videos(Code.DB_PATH, [v["id"] for v in videos])
    if not chunks:
        return {
            "pipeline": f"Pipeline C: Embeddings ({model_id})",
            "query": query,
            "candidates": len(videos),
            "fetch_sec": fetch_sec,
            "rank_sec": 0.0,
            "total_sec": time.perf_counter() - t_total,
            "extra": "No English chunks available to embed",
            "results": [],
        }

    ml_out = run_in_ml_python(
        _EMBED_WORKER,
        {"model_id": model_id, "query": query, "chunks": chunks},
    )

    # Collapse to highest-cosine chunk per video, then apply gentle view-confidence floor
    best_by_vid: dict[str, dict] = {}
    for chunk, sim in zip(chunks, ml_out["scores"]):
        vid = chunk["video_id"]
        if vid not in best_by_vid or sim > best_by_vid[vid]["cosine"]:
            views = max(0, int(chunk.get("views") or 0))
            conf = views / (views + view_prior) if view_prior > 0 else 1.0
            # Soft traction weighting: 80% semantic cosine + 20% traction confidence
            score = float(sim) * (0.80 + 0.20 * conf)
            best_by_vid[vid] = {
                "video_id": vid,
                "title": chunk["title"],
                "views": views,
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
                "cosine": float(sim),
                "score": score,
                "snippet": f"[cos={sim:.3f}] {chunk['text']}",
            }

    ranked = sorted(best_by_vid.values(), key=lambda x: x["score"], reverse=True)
    rank_sec = time.perf_counter() - t1

    return {
        "pipeline": f"Pipeline C: Dense Embeddings ({model_id})",
        "query": query,
        "candidates": len(videos),
        "fetch_sec": fetch_sec,
        "rank_sec": rank_sec,
        "total_sec": time.perf_counter() - t_total,
        "extra": (
            f"device={ml_out['device']}, chunks={len(chunks)}, "
            f"model_load={ml_out['load_sec']:.2f}s, pure_encode={ml_out['encode_sec']:.3f}s"
        ),
        "results": ranked,
    }


if __name__ == "__main__":
    parser = build_arg_parser("Pipeline C: Embedding cosine similarity over chunks")
    parser.add_argument("--tier", choices=list(EMBED_MODELS.keys()), default="fast")
    args = parser.parse_args()
    out = run_pipeline(args.query, max_results=args.max_results, tier=args.tier)
    print_report(out, top_k=args.top_k, as_json=args.json)
