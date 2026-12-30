from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any


class VectorIndex:
    """In-memory vector store for semantic search in a RAG pipeline.

    Each vector is stored with the document it represents. A document is a
    dictionary with a ``"content"`` key, plus any extra metadata. Searches
    compare the query with every stored vector.
    """

    def __init__(
        self,
        distance_metric: str = "cosine",
        embedding_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        """Create an empty index.

        Args:
            distance_metric: ``"cosine"`` or ``"euclidean"``.
            embedding_fn: Function that turns a text into a vector, and a list
                of texts into a list of vectors. Not needed if you only use
                ``add_vector`` and search with vectors.

        Raises:
            ValueError: If ``distance_metric`` is not supported.
        """
        if distance_metric not in ["cosine", "euclidean"]:
            raise ValueError("distance_metric must be 'cosine' or 'euclidean'")

        self.vectors: list[list[float]] = []
        self.documents: list[dict[str, Any]] = []
        self._vector_dim: int | None = None
        self._distance_metric = distance_metric
        self._embedding_fn = embedding_fn

    def add_document(self, document: dict[str, Any]) -> None:
        """Embed a document's content and add it to the index.

        Args:
            document: Dictionary with the text to embed under ``"content"``.

        Raises:
            TypeError: If ``document`` is not a dictionary or its content is
                not a string.
            ValueError: If there is no embedding function, ``"content"`` is
                missing, or the vector dimension does not match the index.
        """
        if not self._embedding_fn:
            raise ValueError(
                "Embedding function not provided during initialization."
            )
        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")
        if "content" not in document:
            raise ValueError(
                "Document dictionary must contain a 'content' key."
            )

        content = document["content"]
        if not isinstance(content, str):
            raise TypeError("Document 'content' must be a string.")

        vector = self._embedding_fn(content)
        self.add_vector(vector=vector, document=document)

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """Embed several documents in one call and add them to the index.

        Calling the embedding function once, instead of once per document,
        helps to avoid API rate limits.

        Args:
            documents: Dictionaries with the text to embed under
                ``"content"``.

        Raises:
            TypeError: If ``documents`` is not a list of dictionaries or a
                document's content is not a string.
            ValueError: If there is no embedding function, ``"content"`` is
                missing, the embedding function returns the wrong number of
                vectors, or a vector dimension does not match the index.
        """
        if not self._embedding_fn:
            raise ValueError(
                "Embedding function not provided during initialization."
            )
        if not isinstance(documents, list):
            raise TypeError("Documents must be a list of dictionaries.")
        for i, document in enumerate(documents):
            if not isinstance(document, dict):
                raise TypeError(f"Document at index {i} must be a dictionary.")
            if "content" not in document:
                raise ValueError(
                    f"Document at index {i} must contain a 'content' key."
                )
            if not isinstance(document["content"], str):
                raise TypeError(
                    f"Document 'content' at index {i} must be a string."
                )
        if not documents:
            return

        vectors = self._embedding_fn(
            [document["content"] for document in documents]
        )
        if len(vectors) != len(documents):
            raise ValueError(
                f"Expected {len(documents)} vectors, got {len(vectors)}"
            )

        for vector, document in zip(vectors, documents):
            self.add_vector(vector=vector, document=document)

    def add_vector(self, vector: list[float], document: dict[str, Any]) -> None:
        """Add an already computed vector and its document to the index.

        The first vector added sets the dimension for the whole index.

        Args:
            vector: The embedding of the document.
            document: Dictionary with a ``"content"`` key.

        Raises:
            TypeError: If ``vector`` is not a list of numbers or ``document``
                is not a dictionary.
            ValueError: If ``"content"`` is missing or the vector dimension
                does not match the index.
        """
        if not isinstance(vector, list) or not all(
            isinstance(x, (int, float)) for x in vector
        ):
            raise TypeError("Vector must be a list of numbers.")
        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")
        if "content" not in document:
            raise ValueError(
                "Document dictionary must contain a 'content' key."
            )

        if not self.vectors:
            self._vector_dim = len(vector)
        elif len(vector) != self._vector_dim:
            raise ValueError(
                f"Inconsistent vector dimension. Expected {self._vector_dim}, got {len(vector)}"
            )

        self.vectors.append(list(vector))
        self.documents.append(document)

    def search(
        self, query: str | list[float], k: int = 1
    ) -> list[tuple[dict[str, Any], float]]:
        """Find the documents closest to a query.

        Args:
            query: The query text, or an already computed query vector.
            k: Maximum number of results to return.

        Returns:
            Up to ``k`` ``(document, distance)`` pairs, closest first. A lower
            distance means a better match. Empty if the index is empty.

        Raises:
            TypeError: If ``query`` is not a string or a list of numbers.
            ValueError: If ``k`` is not positive, the query dimension does not
                match the index, or a string is given without an embedding
                function.
        """
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if not self.vectors:
            return []

        if isinstance(query, str):
            if not self._embedding_fn:
                raise ValueError(
                    "Embedding function not provided for string query."
                )
            query_vector = self._embedding_fn(query)
        elif isinstance(query, list) and all(
            isinstance(x, (int, float)) for x in query
        ):
            query_vector = query
        else:
            raise TypeError(
                "Query must be either a string or a list of numbers."
            )

        if len(query_vector) != self._vector_dim:
            raise ValueError(
                f"Query vector dimension mismatch. Expected {self._vector_dim}, got {len(query_vector)}"
            )

        if self._distance_metric == "cosine":
            dist_func = self._cosine_distance
        else:
            dist_func = self._euclidean_distance

        results = [
            (document, dist_func(query_vector, vector))
            for document, vector in zip(self.documents, self.vectors)
        ]
        results.sort(key=lambda item: item[1])

        return results[:k]

    def _euclidean_distance(
        self, vec1: list[float], vec2: list[float]
    ) -> float:
        """Return the straight-line distance between two vectors."""
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        return math.sqrt(sum((p - q) ** 2 for p, q in zip(vec1, vec2)))

    def _dot_product(self, vec1: list[float], vec2: list[float]) -> float:
        """Return the dot product of two vectors."""
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        return sum(p * q for p, q in zip(vec1, vec2))

    def _magnitude(self, vec: list[float]) -> float:
        """Return the length of a vector."""
        return math.sqrt(sum(x * x for x in vec))

    def _cosine_distance(self, vec1: list[float], vec2: list[float]) -> float:
        """Return ``1 - cosine similarity``, from 0 (same direction) to 2 (opposite).

        Two zero vectors have distance 0. A zero and a non-zero vector have
        distance 1.
        """
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")

        mag1 = self._magnitude(vec1)
        mag2 = self._magnitude(vec2)

        if mag1 == 0 and mag2 == 0:
            return 0.0
        elif mag1 == 0 or mag2 == 0:
            return 1.0

        cosine_similarity = self._dot_product(vec1, vec2) / (mag1 * mag2)
        # Rounding errors can push the value slightly outside [-1, 1].
        cosine_similarity = max(-1.0, min(1.0, cosine_similarity))

        return 1.0 - cosine_similarity

    def __len__(self) -> int:
        """Return the number of stored vectors."""
        return len(self.vectors)

    def __repr__(self) -> str:
        """Return a short summary of the index for debugging."""
        has_embed_fn = "Yes" if self._embedding_fn else "No"
        return f"VectorIndex(count={len(self)}, dim={self._vector_dim}, metric='{self._distance_metric}', has_embedding_fn='{has_embed_fn}')"
