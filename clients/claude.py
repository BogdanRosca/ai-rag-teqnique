from __future__ import annotations

from typing import Any

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel


class RerankedDocuments(BaseModel):
    """Response format Claude must follow when reranking."""

    document_ids: list[str]


class ClaudeClient:
    """Reranks search results with the Claude API.

    The API key is read from the ``ANTHROPIC_API_KEY`` environment variable,
    which can be set in a ``.env`` file.
    """

    def __init__(self, model: str = "claude-opus-5-6") -> None:
        """Create a client.

        Args:
            model: The Claude model to use. It must support structured outputs.
        """
        load_dotenv()
        self.client = Anthropic()
        self.model = model

    def rerank(
        self, documents: list[dict[str, Any]], query_text: str, k: int
    ) -> list[str]:
        """Select and sort the documents most relevant to a question.

        Args:
            documents: Dictionaries with ``"id"`` and ``"content"`` keys.
            query_text: The user's question.
            k: Maximum number of documents to select.

        Returns:
            The ids of the selected documents, most relevant first.

        Raises:
            RuntimeError: If Claude does not return a usable answer.
        """
        joined_documents = "\n".join(
            f"<document>\n"
            f"<document_id>{document['id']}</document_id>\n"
            f"<document_content>{document['content']}</document_content>\n"
            f"</document>"
            for document in documents
        )
        prompt = f"""You are given a set of documents, each with an id.
Select the {k} documents most relevant to the user's question, or all of them if there are fewer.
Return their ids sorted by decreasing relevance, with the most relevant first.

<documents>
{joined_documents}
</documents>

<question>
{query_text}
</question>"""

        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            output_config={"effort": "low"},
            output_format=RerankedDocuments,
            # If the model declines the request, retry it on another model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise RuntimeError(f"Reranking failed: {response.stop_reason}")

        return response.parsed_output.document_ids
