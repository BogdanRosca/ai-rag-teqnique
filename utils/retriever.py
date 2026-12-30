from __future__ import annotations

from typing import Any, Protocol


class SearchIndex(Protocol):
    """Interface an index must have to be used by ``Retriever``."""

    def add_document(self, document: dict[str, Any]) -> None:
        """Add one document to the index."""
        ...

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """Add several documents at once.

        Lets an index embed them in a single request, which avoids Voyage AI
        rate limits.
        """
        ...

    def search(
        self, query: Any, k: int = 1
    ) -> list[tuple[dict[str, Any], float]]:
        """Return up to ``k`` ``(document, score)`` pairs, best match first."""
        ...


class Retriever:
    """Combines several search indexes in a multi-index RAG pipeline.

    Every index is searched with the same query, and the results are merged
    with Reciprocal Rank Fusion (RRF). RRF only uses each document's rank, so
    indexes with different score scales, such as ``VectorIndex`` and
    ``BM25Index``, can be combined.
    """

    def __init__(self, *indexes: SearchIndex) -> None:
        """Create a retriever.

        Args:
            *indexes: The indexes to search. Add documents through the
                retriever, so that every index holds the same ones.

        Raises:
            ValueError: If no index is given.
        """
        if len(indexes) == 0:
            raise ValueError("At least one index must be provided")
        self._indexes = list(indexes)

    def add_document(self, document: dict[str, Any]) -> None:
        """Add a document to every index.

        Args:
            document: Dictionary with the text to index under ``"content"``.
        """
        for index in self._indexes:
            index.add_document(document)

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """Add several documents to every index.

        Prefer this to repeated ``add_document`` calls when an index embeds
        its documents with Voyage AI, to avoid rate limits.

        Args:
            documents: Dictionaries with the text to index under
                ``"content"``.
        """
        for index in self._indexes:
            index.add_documents(documents)

    def search(
        self, query_text: str, k: int = 1, k_rrf: int = 60
    ) -> list[tuple[dict[str, Any], float]]:
        """Search every index and merge the results.

        Each index returns up to ``k * 5`` candidates. A document scores
        ``1 / (k_rrf + rank)`` for each index that returned it, and these are
        added up. Results are matched by object identity, so every index must
        hold the same dictionary objects.

        Args:
            query_text: The query text.
            k: Maximum number of results to return.
            k_rrf: RRF constant. Higher values reduce the advantage of the
                top ranks.

        Returns:
            Up to ``k`` ``(document, score)`` pairs, best match first. Unlike
            the scores of the individual indexes, a higher score means a
            better match.

        Raises:
            TypeError: If ``query_text`` is not a string.
            ValueError: If ``k`` is not positive or ``k_rrf`` is negative.
        """
        if not isinstance(query_text, str):
            raise TypeError("Query text must be a string.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if k_rrf < 0:
            raise ValueError("k_rrf must be non-negative.")

        documents: dict[int, dict[str, Any]] = {}
        ranks: dict[int, list[int]] = {}
        for index in self._indexes:
            results = index.search(query_text, k=k * 5)
            for rank, (document, _) in enumerate(results, start=1):
                doc_id = id(document)
                documents[doc_id] = document
                ranks.setdefault(doc_id, []).append(rank)

        merged = [
            (documents[doc_id], sum(1.0 / (k_rrf + rank) for rank in doc_ranks))
            for doc_id, doc_ranks in ranks.items()
        ]
        merged.sort(key=lambda item: item[1], reverse=True)

        return merged[:k]
