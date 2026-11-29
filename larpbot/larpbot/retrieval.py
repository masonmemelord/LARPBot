"""An in-memory vector index: store chunk embeddings, find the nearest ones.

>>> YOUR FILE. Implement VectorIndex. Run `uv run pytest tests/test_retrieval.py`.

No FAISS, no vector database. Just numpy. For a few hundred chunks a brute
force search is instant, and keeping it in memory is what lets us promise
"never stored".
"""

import numpy as np

from .chunking import Chunk


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        """`vectors` has shape (len(chunks), dim); row i is the embedding of chunks[i]."""
        self.chunks = chunks

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero for zero vectors
        self.vectors = vectors / np.where(norms == 0, 1, norms)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Return the k chunks most similar to `query_vector`, best first.

        Contract (the tests check these):
          1. Results are (chunk, score) pairs sorted by score, highest first.
          2. Scores are cosine similarities, so they fall in [-1, 1].
          3. If k > number of chunks, return all of them.
        """
        # Normalize the query vector
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            raise ValueError("Query vector must not be zero.")
        normalized_query = query_vector / query_norm

        # Normalize the chunk vectors
        chunk_norms = np.linalg.norm(self.vectors, axis=1)
        normalized_chunks = self.vectors / chunk_norms[:, np.newaxis]

        # Compute cosine similarities
        similarities = normalized_chunks @ normalized_query

        # Get the indices of the top k similarities
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        # Prepare the results
        results = [(self.chunks[i], similarities[i]) for i in top_k_indices]
        return float(results)
