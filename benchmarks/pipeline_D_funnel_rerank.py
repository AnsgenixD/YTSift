"""Pipeline D — Two-Stage Funnel (BM25 over all candidates -> Cross-Encoder OR HF LLM on Top 5-8).

Why this exists:
- Running a neural cross-encoder or local LLM over 30 full transcripts (1,000+ chunks) is slow.
- Running FTS5 BM25 + view/recency blend over all 30 takes ~3 ms, narrows down to the top 6-8
  most promising videos + their ~180s best-hit context windows, and hands ONLY those 6-8 windows
  to a Hugging Face model for deep semantic judging.

Supports TWO Hugging Face Stage-2 modes (`--mode reranker` or `--mode llm`):
1. `reranker` (Cross-Encoder — reads query + transcript window jointly, outputs relevance score):
   - `fast`     (~90 MB):  `cross-encoder/ms-marco-MiniLM-L6-v2`
   - `balanced` (~300 MB): `Alibaba-NLP/gte-reranker-modernbert-base`
   - `quality`  (~1.2 GB): `Qwen/Qwen3-Reranker-0.6B`
2. `llm` (Small Local Instruct LLM from Hugging Face — scores 0-10 + 1-line reason):
   - `fast`     (~720 MB): `HuggingFaceTB/SmolLM2-360M-Instruct`
   - `quality`  (~1.2 GB): `Qwen/Qwen3-0.6B`
"""
from __future__ import annotations

import time

from _shared import (
    build_arg_parser,
    ensure_fetched_videos,
    load_core,
    print_report,
    run_in_ml_python,
)

RERANKER_MODELS = {
    "fast": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "balanced": "Alibaba-NLP/gte-reranker-modernbert-base",
    "quality": "Qwen/Qwen3-Reranker-0.6B",
}

LLM_MODELS = {
    "fast": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "balanced": "Qwen/Qwen3-0.6B",
    "quality": "Qwen/Qwen3-0.6B",
}

_FUNNEL_WORKER = """
import math, re, time
import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"
mode = PAYLOAD["mode"]
model_id = PAYLOAD["model_id"]
query = PAYLOAD["query"]
items = PAYLOAD["items"]

t_load0 = time.perf_counter()
if mode == "reranker":
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(model_id, device=device, trust_remote_code=True)
    load_sec = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    pairs = [(query, f"{it['title']}. {it['window_text'][:1800]}") for it in items]
    raw_scores = model.predict(pairs, show_progress_bar=False)
    # Sigmoid maps unbounded logits into 0..1 probability
    probs = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]
    reasons = [f"cross_encoder_logit={float(s):.2f}" for s in raw_scores]
    infer_sec = time.perf_counter() - t_inf0
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if device == "mps" else torch.float32
    llm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    llm.eval()
    load_sec = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    probs, reasons = [], []
    for it in items:
        prompt_user = (
            f"Study request: {query}\\n"
            f"Video title: {it['title']}\\n"
            f"Transcript excerpt: {it['window_text'][:1200]}\\n\\n"
            "Rate how directly and clearly this excerpt teaches the study request from 0 to 10. "
            "Reply on ONE line starting with SCORE: <0-10> | REASON: <short reason>."
        )
        msgs = [{"role": "user", "content": prompt_user}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = llm.generate(**inputs, max_new_tokens=36, do_sample=False)
        gen = tok.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        gen_line = gen.splitlines()[0] if gen else ""
        m = re.search(r"(\\d+(?:\\.\\d+)?)", gen_line)
        val = min(10.0, max(0.0, float(m.group(1)))) if m else 5.0
        probs.append(val / 10.0)
        reasons.append(gen_line[:110])
    infer_sec = time.perf_counter() - t_inf0

RESULT = {
    "device": device,
    "load_sec": load_sec,
    "infer_sec": infer_sec,
    "probs": probs,
    "reasons": reasons,
}
"""


def run_pipeline(
    query: str,
    max_results: int = 20,
    stage1_k: int = 6,
    mode: str = "reranker",
    tier: str = "fast",
    window_sec: float = 180.0,
) -> dict:
    Code = load_core()
    model_id = RERANKER_MODELS[tier] if mode == "reranker" else LLM_MODELS[tier]
    t_total = time.perf_counter()

    # 1. Fetch/cache transcripts for all candidates
    t0 = time.perf_counter()
    videos = ensure_fetched_videos(query, max_results=max_results)
    fetch_sec = time.perf_counter() - t0

    # 2. Stage 1: Fast BM25 + traction blend -> top `stage1_k` candidates
    t1 = time.perf_counter()
    stage1 = Code.rank_videos(query, videos, scope_to_search=True)[:stage1_k]
    t_stage1 = time.perf_counter() - t1

    if not stage1:
        return {
            "pipeline": f"Pipeline D: Funnel BM25 -> {mode.upper()} ({model_id})",
            "query": query,
            "candidates": len(videos),
            "fetch_sec": fetch_sec,
            "rank_sec": t_stage1,
            "total_sec": time.perf_counter() - t_total,
            "extra": "No Stage-1 BM25 hits",
            "results": [],
        }

    # Build ~180s context windows around each Stage-1 winner's best timestamp
    items = []
    for h in stage1:
        mid = (h["start_sec"] + h["end_sec"]) / 2.0
        ctx = Code.get_context_window(h["video_id"], mid, window_sec=window_sec)
        window_text = " ".join((s.get("text") or "").strip() for s in ctx)
        items.append(
            {
                "video_id": h["video_id"],
                "title": h["title"],
                "views": h["views"],
                "start_sec": h["start_sec"],
                "stage1_blend": h["blend_score"],
                "matched_snippet": h["matched_snippet"],
                "window_text": window_text or h["matched_snippet"],
            }
        )

    # 3. Stage 2: Hugging Face Cross-Encoder or Local HF Instruct LLM on only the top `stage1_k`
    ml_out = run_in_ml_python(
        _FUNNEL_WORKER,
        {"mode": mode, "model_id": model_id, "query": query, "items": items},
    )

    final = []
    for it, prob, reason in zip(items, ml_out["probs"], ml_out["reasons"]):
        # Combine Stage-2 neural relevance (70%) with Stage-1 BM25+traction prior (30%)
        final_score = 0.70 * float(prob) + 0.30 * float(it["stage1_blend"])
        final.append(
            {
                "video_id": it["video_id"],
                "title": it["title"],
                "views": it["views"],
                "start_sec": it["start_sec"],
                "score": final_score,
                "neural_prob": float(prob),
                "stage1_score": it["stage1_blend"],
                "snippet": f"[{reason}] {it['matched_snippet']}",
            }
        )

    final.sort(key=lambda x: x["score"], reverse=True)
    rank_sec = time.perf_counter() - t1

    return {
        "pipeline": f"Pipeline D: Funnel (BM25@{len(videos)} -> {mode.upper()}@{len(items)} {model_id})",
        "query": query,
        "candidates": len(videos),
        "fetch_sec": fetch_sec,
        "rank_sec": rank_sec,
        "total_sec": time.perf_counter() - t_total,
        "extra": (
            f"device={ml_out['device']}, stage1_bm25={t_stage1*1000:.1f}ms, "
            f"model_load={ml_out['load_sec']:.2f}s, stage2_infer={ml_out['infer_sec']:.3f}s"
        ),
        "results": final,
    }


if __name__ == "__main__":
    parser = build_arg_parser("Pipeline D: BM25 -> Cross-Encoder / Local HF LLM Funnel")
    parser.add_argument("--mode", choices=["reranker", "llm"], default="reranker")
    parser.add_argument("--tier", choices=["fast", "balanced", "quality"], default="fast")
    parser.add_argument("--stage1-k", type=int, default=6, help="Candidates passed to Stage 2")
    args = parser.parse_args()
    out = run_pipeline(
        args.query,
        max_results=args.max_results,
        stage1_k=args.stage1_k,
        mode=args.mode,
        tier=args.tier,
    )
    print_report(out, top_k=args.top_k, as_json=args.json)
