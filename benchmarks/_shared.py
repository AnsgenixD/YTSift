"""Shared helpers for Pipeline A-F ablation benchmarks in `benchmarks/`.

Imports `ytsift.engine` directly from `../src` and optionally bridges to a local PyTorch /
SentenceTransformers Python interpreter (`YTSIFT_ML_PYTHON` or `~/miniforge3/bin/python`)
when testing neural pipelines C and D from a lightweight CLI virtualenv.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python3"
ML_PYTHON = Path(
    os.environ.get("YTSIFT_ML_PYTHON", str(Path.home() / "miniforge3" / "bin" / "python"))
)


def load_core():
    """Import `ytsift.engine` from `src/`."""
    from ytsift import engine  # type: ignore

    return engine


def ensure_fetched_videos(query: str, max_results: int = 15, max_concurrency: int = 5) -> list[dict]:
    """Fetch + cache videos/transcripts via `ytsift.engine.fetch_candidates`."""
    try:
        engine = load_core()
        return asyncio.run(
            engine.fetch_candidates(query, max_results=max_results, max_concurrency=max_concurrency)
        )
    except ModuleNotFoundError:
        if not VENV_PYTHON.exists():
            raise
        code_snippet = (
            "import asyncio, json, sys; "
            f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
            "from ytsift import engine; "
            f"v = asyncio.run(engine.fetch_candidates({query!r}, max_results={max_results}, max_concurrency={max_concurrency})); "
            "slim = [{k: x.get(k) for k in ('id','title','channel','duration','views','upload_date','lang')} for x in v]; "
            "print('__JSON_START__'); print(json.dumps(slim))"
        )
        proc = subprocess.run(
            [str(VENV_PYTHON), "-c", code_snippet],
            check=True,
            text=True,
            capture_output=True,
        )
        out = proc.stdout
        if "__JSON_START__" in out:
            pre, payload = out.split("__JSON_START__", 1)
            if pre.strip():
                print(pre.strip())
            return json.loads(payload.strip())
        raise RuntimeError(f"Unexpected worker output: {proc.stderr or out}")


def run_in_ml_python(worker_script: str, payload: dict) -> dict:
    """Run a PyTorch / Hugging Face scoring snippet (in-process if `torch` is available,
    otherwise via `YTSTUDY_ML_PYTHON`)."""
    try:
        import torch  # noqa: F401

        use_subproc = False
    except ModuleNotFoundError:
        use_subproc = True

    if not use_subproc:
        namespace: dict = {"PAYLOAD": payload}
        exec(worker_script, namespace)
        return namespace["RESULT"]

    if not ML_PYTHON.exists():
        raise RuntimeError(
            f"PyTorch is not installed in the active virtualenv and ML interpreter was not found at {ML_PYTHON}. "
            "Install `sentence-transformers` or set YTSIFT_ML_PYTHON=/path/to/python."
        )

    wrapper = (
        "import json, sys\n"
        "PAYLOAD = json.loads(sys.stdin.read())\n"
        f"{worker_script}\n"
        "print('__ML_JSON__')\n"
        "print(json.dumps(RESULT))\n"
    )
    proc = subprocess.run(
        [str(ML_PYTHON), "-c", wrapper],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ML worker failed:\n{proc.stderr}")
    if "__ML_JSON__" not in proc.stdout:
        raise RuntimeError(f"Missing JSON marker from ML worker:\n{proc.stdout}\n{proc.stderr}")
    logs, raw_json = proc.stdout.split("__ML_JSON__", 1)
    if logs.strip():
        print(logs.strip())
    return json.loads(raw_json.strip())


def build_arg_parser(description: str, default_max_results: int = 15) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("query", nargs="?", default="kalman filter intuition explained", help="Search query")
    p.add_argument("--max-results", type=int, default=default_max_results, help="Candidate videos to search")
    p.add_argument("--top-k", type=int, default=5, help="Top ranked results to display")
    p.add_argument("--json", action="store_true", help="Emit structured JSON only")
    return p


def print_report(result: dict, top_k: int = 5, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(f"\n=== {result['pipeline']} ===")
    print(f"Query:      {result['query']}")
    print(f"Candidates: {result.get('candidates', 0)}")
    print(
        f"Timings:    fetch={result['fetch_sec']:.3f}s | "
        f"rank={result['rank_sec']:.3f}s | total={result['total_sec']:.3f}s"
    )
    if result.get("extra"):
        print(f"Notes:      {result['extra']}")
    print("-" * 76)
    for idx, item in enumerate(result["results"][:top_k], 1):
        vid = item["video_id"]
        start = int(item.get("start_sec") or 0)
        url = f"https://www.youtube.com/watch?v={vid}" + (f"&t={start}s" if start > 0 else "")
        views = item.get("views")
        views_str = f"{views:,}" if isinstance(views, int) else "?"
        print(
            f"#{idx} score={item['score']:.3f} | views={views_str:>9} | "
            f"t={start:>4}s | {item.get('title')}"
        )
        print(f"   {url}")
        if item.get("snippet"):
            print(f"   {item['snippet'][:160]}")
