# Ranking Pipeline Ablations (`A`–`F`)

Standalone scripts used to benchmark retrieval, ranking, and latency trade-offs before locking in `ytsift`'s production engine:

| Script | Strategy | Extra Dependencies |
| :--- | :--- | :--- |
| `pipeline_A_title_desc_bm25.py` | **Zero-transcript baseline:** in-memory SQLite FTS5 BM25 over title + description + channel | None |
| `pipeline_B_bm25_rrf_blend.py` | **Reciprocal Rank Fusion ($k=60$):** merges transcript BM25 rank with traction-weighted views/day + recency rank | None |
| `pipeline_C_embeddings.py` | **Dense bi-encoder cosine similarity** (`BAAI/bge-small-en-v1.5` / `arctic-embed` / `Qwen3-Embedding-0.6B`) over chunks | `sentence-transformers`, `torch` |
| `pipeline_D_funnel_rerank.py` | **Two-stage funnel:** FTS5 BM25 over all candidates → Cross-Encoder (`ms-marco-MiniLM-L6-v2` / `ModernBERT` / `Qwen3-Reranker-0.6B`) or small local Instruct LLM on top-K ~180s windows | `sentence-transformers` / `transformers`, `torch` |
| `pipeline_E_chunk_moments.py` | **Timestamped moment retrieval:** ranks distinct non-overlapping teaching moments (`&t=<sec>s`) rather than 1 row per video | None |
| `pipeline_F_streaming_early_exit.py` | **Streaming `asyncio.as_completed` + early exit:** cancels slow straggler fetches once $N$ high-confidence hits arrive | None |

## Running a Benchmark Script

```bash
python benchmarks/pipeline_A_title_desc_bm25.py "8086 stack operations push pop" --max-results 12
python benchmarks/pipeline_B_bm25_rrf_blend.py "8086 stack operations push pop" --max-results 12
python benchmarks/pipeline_D_funnel_rerank.py "8086 stack operations push pop" --mode reranker --tier fast
```
