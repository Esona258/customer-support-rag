from __future__ import annotations

import sys
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from openai import OpenAI

# Ensure project root is on the Python path so 'src' imports work
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.utils import clean_text


@dataclass
class RAGConfig:
    """
    Configuration object for the RAG system.
    Keeping settings here makes the code easier to reason about and change.
    """
    vector_dir: Path
    model: str
    embed_model: str
    top_k: int = 5


class RAGEngine:
    """
    Core RAG (Retrieval-Augmented Generation) engine.

    Responsibilities:
    1) Load the FAISS index and metadata created earlier
    2) Retrieve the most relevant tickets for a new query
    3) Generate an answer using retrieved tickets as context
    """

    def __init__(self, client: OpenAI, cfg: RAGConfig):
        self.client = client
        self.cfg = cfg

        # Expected files created by prepare_vectors.py
        self.index_path = cfg.vector_dir / "faiss.index"
        self.meta_path = cfg.vector_dir / "meta.jsonl"

        if not self.index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {self.index_path}. "
                "Run python scripts/prepare_vectors.py first."
            )

        if not self.meta_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found at {self.meta_path}. "
                "Run python scripts/prepare_vectors.py first."
            )

        # Load FAISS index into memory
        self.index = faiss.read_index(str(self.index_path))

        # Load metadata (one row per vector)
        self.meta = self._load_metadata(self.meta_path)

        # Sanity check: vectors and metadata must align
        if self.index.ntotal != len(self.meta):
            raise ValueError(
                "FAISS index size does not match metadata length. "
                "Rebuild the vector store."
            )

    def _load_metadata(self, path: Path) -> List[Dict[str, Any]]:
        """
        Load metadata from JSONL file.
        Each line corresponds to one vector in the FAISS index.
        """
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
        return rows

    def _embed_query(self, query: str) -> np.ndarray:
        """
        Convert a user query into an embedding vector.
        The vector is normalized so cosine similarity works correctly.
        """
        query = clean_text(query)

        resp = self.client.embeddings.create(
            model=self.cfg.embed_model,
            input=query
        )

        vec = np.array(resp.data[0].embedding, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(vec)
        return vec

    def retrieve(self, query: str, top_k: int | None = None) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most similar tickets for the user query.
        """
        k = top_k or self.cfg.top_k

        query_vec = self._embed_query(query)

        scores, indices = self.index.search(query_vec, k)

        results = []
        for rank in range(k):
            idx = int(indices[0][rank])
            if idx < 0:
                continue

            row = dict(self.meta[idx])
            row["score"] = float(scores[0][rank])
            results.append(row)

        return results

    def _format_context(self, hits: List[Dict[str, Any]]) -> str:
        """
        Format retrieved tickets into a readable context block for the LLM.
        """
        blocks = []

        for h in hits:
            blocks.append(
                f"[Ticket {h.get('ticket_id')} | Score: {h.get('score'):.4f}]\n"
                f"Category: {h.get('category')}\n"
                f"Intent: {h.get('intent')}\n"
                f"Flags: {h.get('flags')}\n"
                f"Instruction: {h.get('instruction')}\n"
                f"Response: {h.get('response')}"
            )

        return "\n\n---\n\n".join(blocks)

    def generate_answer(self, query: str, hits: List[Dict[str, Any]]) -> str:
        """
        Generate a single grounded answer using retrieved tickets.
        """
        context = self._format_context(hits)

        system_prompt = (
            "You are a customer support assistant.\n"
            "Use ONLY the provided ticket context to answer.\n"
            "If the context is insufficient, ask one clarifying question.\n"
            "Keep the answer concise and helpful."
        )

        user_prompt = (
            f"Customer question:\n{clean_text(query)}\n\n"
            f"Relevant ticket context:\n{context}"
        )

        resp = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        return resp.choices[0].message.content.strip()
