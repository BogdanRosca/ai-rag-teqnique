from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from typing import Any


class BM25Index:
    """In-memory BM25 index for lexical search in a RAG pipeline.

    BM25 ranks documents by the query terms they contain, giving more weight
    to rare terms. It finds exact matches, such as IDs and names, that
    semantic search can miss. A document is a dictionary with a ``"content"``
    key, plus any extra metadata.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] | None = None,
    ) -> None:
        """Create an empty index.

        Args:
            k1: How much repeated terms raise the score. Higher values give
                repetition more weight.
            b: How much long documents are penalised, from 0 (not at all) to
                1 (fully).
            tokenizer: Function that splits a text into terms. By default,
                text is lowercased and split on non-word characters.
        """
        self.documents: list[dict[str, Any]] = []
        self._corpus_tokens: list[list[str]] = []
        self._doc_len: list[int] = []
        self._doc_freqs: dict[str, int] = {}
        self._avg_doc_len: float = 0.0
        self._idf: dict[str, float] = {}
        self._index_built: bool = False

        self.k1 = k1
        self.b = b
        self._tokenizer = tokenizer if tokenizer else self._default_tokenizer

    def add_document(self, document: dict[str, Any]) -> None:
        """Tokenize a document's content and add it to the index.

        Args:
            document: Dictionary with the text to index under ``"content"``.

        Raises:
            TypeError: If ``document`` is not a dictionary or its content is
                not a string.
            ValueError: If ``"content"`` is missing.
        """
        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")
        if "content" not in document:
            raise ValueError(
                "Document dictionary must contain a 'content' key."
            )

        content = document["content"]
        if not isinstance(content, str):
            raise TypeError("Document 'content' must be a string.")

        doc_tokens = self._tokenizer(content)

        self.documents.append(document)
        self._corpus_tokens.append(doc_tokens)
        self._update_stats_add(doc_tokens)

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """Add several documents to the index.

        All documents are checked first, so none are added if one is invalid.

        Args:
            documents: Dictionaries with the text to index under
                ``"content"``.

        Raises:
            TypeError: If ``documents`` is not a list of dictionaries or a
                document's content is not a string.
            ValueError: If ``"content"`` is missing.
        """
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

        for document in documents:
            self.add_document(document)

    def search(
        self,
        query_text: str,
        k: int = 1,
        score_normalization_factor: float = 0.1,
    ) -> list[tuple[dict[str, Any], float]]:
        """Find the documents that best match the terms in a query.

        Raw BM25 scores are converted with ``exp(-factor * score)``, so that a
        lower score means a better match, as with ``VectorIndex`` distances.
        The two scales are still not directly comparable.

        Args:
            query_text: The query text.
            k: Maximum number of results to return.
            score_normalization_factor: How quickly the converted score drops
                towards 0 as the raw BM25 score grows.

        Returns:
            Up to ``k`` ``(document, score)`` pairs, best match first, with
            scores between 0 and 1. Documents that share no terms with the
            query are left out, so the list can be empty.

        Raises:
            TypeError: If ``query_text`` is not a string.
            ValueError: If ``k`` is not positive.
        """
        if not isinstance(query_text, str):
            raise TypeError("Query text must be a string.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if not self.documents:
            return []

        if not self._index_built:
            self._build_index()

        if self._avg_doc_len == 0:
            return []

        query_tokens = self._tokenizer(query_text)
        if not query_tokens:
            return []

        raw_scores = []
        for i, document in enumerate(self.documents):
            raw_score = self._compute_bm25_score(query_tokens, i)
            if raw_score > 1e-9:
                raw_scores.append((document, raw_score))

        raw_scores.sort(key=lambda item: item[1], reverse=True)

        return [
            (document, math.exp(-score_normalization_factor * raw_score))
            for document, raw_score in raw_scores[:k]
        ]

    def _default_tokenizer(self, text: str) -> list[str]:
        """Lowercase a text and split it on non-word characters."""
        tokens = re.split(r"\W+", text.lower())
        return [token for token in tokens if token]

    def _update_stats_add(self, doc_tokens: list[str]) -> None:
        """Record a new document's length and terms, and mark the index stale."""
        self._doc_len.append(len(doc_tokens))

        for token in set(doc_tokens):
            self._doc_freqs[token] = self._doc_freqs.get(token, 0) + 1

        self._index_built = False

    def _calculate_idf(self) -> None:
        """Compute each term's inverse document frequency (rarer is higher)."""
        doc_count = len(self.documents)
        self._idf = {
            term: math.log(((doc_count - freq + 0.5) / (freq + 0.5)) + 1)
            for term, freq in self._doc_freqs.items()
        }

    def _build_index(self) -> None:
        """Compute the statistics that depend on the whole set of documents."""
        self._avg_doc_len = sum(self._doc_len) / len(self.documents)
        self._calculate_idf()
        self._index_built = True

    def _compute_bm25_score(
        self, query_tokens: list[str], doc_index: int
    ) -> float:
        """Return a document's raw BM25 score for a query (higher is better)."""
        score = 0.0
        doc_term_counts = Counter(self._corpus_tokens[doc_index])
        doc_length = self._doc_len[doc_index]

        for token in query_tokens:
            if token not in self._idf:
                continue

            idf = self._idf[token]
            term_freq = doc_term_counts.get(token, 0)

            numerator = idf * term_freq * (self.k1 + 1)
            denominator = term_freq + self.k1 * (
                1 - self.b + self.b * (doc_length / self._avg_doc_len)
            )
            # The small constant avoids dividing by zero.
            score += numerator / (denominator + 1e-9)

        return score

    def __len__(self) -> int:
        """Return the number of indexed documents."""
        return len(self.documents)

    def __repr__(self) -> str:
        """Return a short summary of the index for debugging."""
        return f"BM25Index(count={len(self)}, k1={self.k1}, b={self.b}, index_built={self._index_built})"
