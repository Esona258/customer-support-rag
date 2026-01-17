
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to Python path so 'src' can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
from dotenv import load_dotenv
from openai import OpenAI


# We reuse our text cleaner so embeddings are consistent
from src.utils import clean_text


def main():
    """
    This script builds the vector database (FAISS) from the CSV.

    What this script does (end-to-end):
    1) Load the dataset: data/customer_support.csv
    2) Build a text block per row using columns:
       flags, instruction, category, intent, response
    3) Create embeddings for each row (in batches to reduce cost + memory)
    4) Store embeddings in a FAISS index (cosine similarity)
    5) Save the index + metadata to vector_store/ so we can reuse it later

    You should run this script ONE TIME (or whenever the dataset changes).
    """

    # Load .env variables (OPENAI_API_KEY, model names)
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not found. Make sure you created a .env file and saved your key inside it."
        )

    # Embedding model used for retrieval
    embed_model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    # Paths
    data_path = Path("data/customer_support.csv")
    out_dir = Path("vector_store")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Make sure your CSV is saved as data/customer_support.csv"
        )

    # Load CSV into a DataFrame
    df = pd.read_csv(data_path)

    # Validate required columns (we fail early with a clear message)
    required_cols = {"flags", "instruction", "category", "intent", "response"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Your CSV is missing these columns: {missing}\n"
            f"Columns found: {list(df.columns)}"
        )

    # Build combined text for each row
    # Why: retrieval works better when embeddings include both the question + response context
    texts = []
    meta_rows = []

    for i, row in df.iterrows():
        flags = clean_text(row["flags"])
        instruction = clean_text(row["instruction"])
        category = clean_text(row["category"])
        intent = clean_text(row["intent"])
        response = clean_text(row["response"])

        combined_text = (
            f"Category: {category}\n"
            f"Intent: {intent}\n"
            f"Flags: {flags}\n"
            f"Instruction: {instruction}\n"
            f"Response: {response}"
        )

        texts.append(combined_text)

        # Metadata is saved so the UI can show what was retrieved later
        meta_rows.append({
            "ticket_id": str(i),
            "flags": flags,
            "category": category,
            "intent": intent,
            "instruction": instruction,
            "response": response,
        })

    # Create OpenAI client
    client = OpenAI(api_key=api_key)

    # Create embeddings in batches
    # Why: sending everything at once can be slow or fail for large datasets
    batch_size = 64
    vectors = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        # Ask the embeddings model to convert text -> vector representation
        resp = client.embeddings.create(model=embed_model, input=batch)

        # Keep vectors in the same order as the input texts
        batch_vecs = [item.embedding for item in resp.data]
        vectors.extend(batch_vecs)

    # Convert vectors list -> numpy matrix (FAISS expects float32)
    X = np.array(vectors, dtype="float32")

    # Normalize vectors so inner product behaves like cosine similarity
    faiss.normalize_L2(X)

    dim = X.shape[1]

    # IndexFlatIP = simple inner product index
    # With normalized vectors, IP = cosine similarity
    index = faiss.IndexFlatIP(dim)
    index.add(X)

    # Save FAISS index to disk (so we don't rebuild each time)
    faiss.write_index(index, str(out_dir / "faiss.index"))

    # Save metadata as JSONL (one JSON per line, same order as vectors)
    meta_path = out_dir / "meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for row in meta_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Save small info file for debugging / proof
    info = {
        "rows": len(meta_rows),
        "dim": dim,
        "embed_model": embed_model,
        "index_type": "IndexFlatIP (cosine similarity using normalized vectors)"
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("✅ Vector store built successfully.")
    print(f"Saved index: {out_dir / 'faiss.index'}")
    print(f"Saved metadata: {out_dir / 'meta.jsonl'}")
    print(f"Saved info: {out_dir / 'info.json'}")


if __name__ == "__main__":
    main()
