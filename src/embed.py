#!/usr/bin/env python3
"""Embedding pipeline for the RAG nutrition evaluation corpus (Stage 3)."""

import argparse
from datetime import datetime, timezone
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks_u12_t200_o30.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"
EMBEDDINGS_PATH = RESULTS_DIR / "embeddings.json"
VECTOR_INDEX_PATH = RESULTS_DIR / "vector_index.pkl"

EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_BATCH_SIZE = 20
MAX_RETRIES = 5


def _redact(text: str, secret: str | None) -> str:
    """Redact API key from any exception message."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _is_quota_or_transient_error(exc: Exception) -> bool:
    """Detect HTTP 429 quota/rate-limit or transient 5xx errors."""
    code = getattr(exc, "code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).upper()
    markers = ("429", "RESOURCE_EXHAUSTED", "QUOTA", "RATE", "TOO MANY REQUESTS", "503", "UNAVAILABLE")
    return any(m in msg for m in markers)


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    """Load chunk objects from a UTF-8 JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_every: int | None = None,
    return_stats: bool = False,
) -> list[list[float]] | tuple[list[list[float]], int]:
    """Embed a list of strings with Gemini embedding API using batching and retry."""
    load_dotenv(dotenv_path=ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(f"GEMINI_API_KEY is missing or empty in {ENV_PATH.name}")
    api_key = api_key.strip()

    if not texts:
        return ([], 0) if return_stats else []

    client = genai.Client(api_key=api_key)
    config = types.EmbedContentConfig(task_type=task_type)

    all_embeddings: list[list[float]] = []
    api_calls = 0
    next_progress = progress_every if progress_every else None
    total = len(texts)

    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]

        for attempt in range(MAX_RETRIES + 1):
            try:
                api_calls += 1
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=config,
                )
                if not response.embeddings or len(response.embeddings) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} embeddings, got "
                        f"{0 if not response.embeddings else len(response.embeddings)}"
                    )
                for emb in response.embeddings:
                    if not emb.values:
                        raise RuntimeError("Received empty embedding vector from API.")
                    all_embeddings.append(list(emb.values))
                break
            except Exception as exc:
                safe_msg = _redact(str(exc), api_key)
                if attempt < MAX_RETRIES and _is_quota_or_transient_error(exc):
                    # Exponential backoff: 2s, 4s, 8s, 16s, 32s (+ jitter) -> covers 60s TPM window
                    wait_s = (2 ** (attempt + 1)) + random.uniform(0.0, 0.5)
                    print(
                        f"  [Quota/transient error on batch starting at {start}; "
                        f"retry {attempt + 1}/{MAX_RETRIES} in {wait_s:.1f}s] {safe_msg}"
                    )
                    time.sleep(wait_s)
                else:
                    raise RuntimeError(f"Embedding failed after {attempt} retries: {safe_msg}") from None

        done = len(all_embeddings)
        while next_progress is not None and done >= next_progress:
            print(f"Progress: {next_progress}/{total} chunks embedded")
            next_progress += progress_every  # type: ignore[operator]

        # 1-second delay between batches when batching fewer than 100 at a time
        if batch_size < 100 and (start + batch_size) < total:
            time.sleep(1.0)

    if progress_every and total % progress_every != 0:
        print(f"Progress: {total}/{total} chunks embedded")

    if return_stats:
        return all_embeddings, api_calls
    return all_embeddings


def run_smoke_test() -> None:
    """STEP 1: Embed only the first 3 chunks using text_with_header and verify self-dot-product."""
    chunks = load_chunks(CHUNKS_PATH)[:3]
    chunk_ids = [c["chunk_id"] for c in chunks]
    texts = [c["text_with_header"] for c in chunks]

    vectors = embed_texts(texts)  # defaults to task_type="RETRIEVAL_DOCUMENT"
    assert isinstance(vectors, list) and len(vectors) == 3

    dim = len(vectors[0])
    print(f"Smoke test chunk_ids: {chunk_ids}")
    print(f"Model used: {EMBEDDING_MODEL}")
    print(f"Embedding dimension: {dim}")

    for cid, vec in zip(chunk_ids, vectors):
        arr = np.asarray(vec, dtype=np.float64)
        self_dot = float(np.dot(arr, arr))
        approx_one = bool(np.isclose(self_dot, 1.0, atol=1e-3))
        print(f"  {cid} self dot product: {self_dot:.6f} (approx 1.0: {approx_one})")
        if not approx_one:
            raise AssertionError(f"Self dot product for {cid} is {self_dot}, expected ~1.0")


def run_full_embedding() -> None:
    """STEP 2: Embed all 187 chunks using text_with_header and save to results/embeddings.json."""
    chunks = load_chunks(CHUNKS_PATH)
    chunk_ids = [c["chunk_id"] for c in chunks]
    texts = [c["text_with_header"] for c in chunks]

    t0 = time.perf_counter()
    result = embed_texts(
        texts,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=20,
        progress_every=20,
        return_stats=True,
    )
    assert isinstance(result, tuple)
    vectors, api_calls = result
    elapsed = time.perf_counter() - t0

    if len(vectors) != len(chunk_ids):
        raise RuntimeError(f"Mismatch: {len(vectors)} vectors for {len(chunk_ids)} chunks")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = [{"chunk_id": cid, "embedding": vec} for cid, vec in zip(chunk_ids, vectors)]
    with open(EMBEDDINGS_PATH, "w", encoding="utf-8") as f:
        f.write("[\n")
        for i, rec in enumerate(records):
            comma = "," if i < len(records) - 1 else ""
            f.write("  " + json.dumps(rec) + comma + "\n")
        f.write("]\n")

    dim = len(vectors[0]) if vectors else 0
    print(f"Saved embeddings to: {EMBEDDINGS_PATH}")
    print(f"Total chunks embedded: {len(vectors)}")
    print(f"Embedding dimension: {dim}")
    print(f"Time taken: {elapsed:.2f} s")
    print(f"Approximate API calls made: {api_calls}")


def run_build_index() -> None:
    """STEP 3: Build L2-normalised numpy vector index, pickle it, and run retrieval sanity check."""
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(f"Missing {EMBEDDINGS_PATH}; run --step full first.")

    with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    chunk_ids = [r["chunk_id"] for r in records]
    raw_matrix = np.asarray([r["embedding"] for r in records], dtype=np.float32)
    norms = np.linalg.norm(raw_matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Encountered zero-norm embedding vector.")
    matrix = raw_matrix / norms

    index_dict = {
        "chunk_ids": chunk_ids,
        "matrix": matrix,
        "model_name": EMBEDDING_MODEL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": "u12_t200_o30",
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(VECTOR_INDEX_PATH, "wb") as f:
        pickle.dump(index_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Reload saved pickle to verify persistence
    with open(VECTOR_INDEX_PATH, "rb") as f:
        loaded = pickle.load(f)

    print(f"Saved vector index to: {VECTOR_INDEX_PATH}")
    print(f"Index keys: {list(loaded.keys())}")
    print(f"Matrix shape: {loaded['matrix'].shape}, dtype: {loaded['matrix'].dtype}")
    row_norms = np.linalg.norm(loaded["matrix"], axis=1)
    print(f"Row L2 norms min/max: {row_norms.min():.6f} / {row_norms.max():.6f}")

    # Sanity check query
    query = "maximum daily sodium intake adults"
    q_vecs = embed_texts([query], task_type="RETRIEVAL_QUERY")
    assert isinstance(q_vecs, list) and len(q_vecs) == 1
    q_vec = np.asarray(q_vecs[0], dtype=np.float32)
    q_vec = q_vec / np.linalg.norm(q_vec)

    scores = loaded["matrix"] @ q_vec
    top5_idx = np.argsort(scores)[::-1][:5]

    chunks_by_id = {c["chunk_id"]: c for c in load_chunks(CHUNKS_PATH)}
    top5_ids = [loaded["chunk_ids"][int(i)] for i in top5_idx]

    print(f"\nSanity check query: {query!r} (task_type='RETRIEVAL_QUERY')")
    print("Top 5 chunks:")
    for rank, idx in enumerate(top5_idx, start=1):
        cid = loaded["chunk_ids"][int(idx)]
        score = float(scores[int(idx)])
        snippet = chunks_by_id[cid]["text"][:60].replace("\n", " ")
        print(f"  {rank}. {cid} (cosine={score:.4f}): {snippet!r}")

    expected_hits = {
        "D06-c001", "D06-c002", "D06-c003", "D06-c004", "D06-c005",
        "D01-c001", "D01-c002", "D01-c003",
    }
    matched = [cid for cid in top5_ids if cid in expected_hits]
    print(f"Expected sodium/salt chunks found in top 5: {matched}")
    if not matched:
        raise AssertionError("Sanity check failed: no expected D06 or D01 chunk in top 5.")
    print("SANITY_CHECK_PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 embedding pipeline")
    parser.add_argument(
        "--step",
        choices=["smoke", "full", "index"],
        default="smoke",
        help="Pipeline step to run",
    )
    args = parser.parse_args()
    if args.step == "smoke":
        run_smoke_test()
    elif args.step == "full":
        run_full_embedding()
    elif args.step == "index":
        run_build_index()


if __name__ == "__main__":
    main()
