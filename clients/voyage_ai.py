from __future__ import annotations

import voyageai
from dotenv import load_dotenv


class VoyageClient:
    """Generates text embeddings with the Voyage AI API.

    The API key is read from the ``VOYAGE_API_KEY`` environment variable,
    which can be set in a ``.env`` file.
    """

    def __init__(self) -> None:
        load_dotenv()
        self.client = voyageai.Client()

    def generate_embedding(
        self,
        chunks: str | list[str],
        model: str = "voyage-3-large",
        input_type: str = "query",
    ) -> list[float] | list[list[float]]:
        """Embed a single text or a list of texts.

        Args:
            chunks: The text, or list of texts, to embed.
            model: The Voyage AI embedding model to use.
            input_type: ``"query"`` for search queries, or ``"document"`` for
                the chunks being indexed.

        Returns:
            One embedding vector if ``chunks`` is a string, or a list of
            vectors in the same order if it is a list.
        """
        is_list = isinstance(chunks, list)
        texts = chunks if is_list else [chunks]
        result = self.client.embed(texts, model=model, input_type=input_type)
        return result.embeddings if is_list else result.embeddings[0]
