import re


class Chunker:
    """Splits documents into smaller chunks for a RAG pipeline."""

    SECTION_PATTERN = r"\n## "

    def chunk_by_section(self, document_text: str) -> list[str]:
        """Split a Markdown document into one chunk per level-2 (``## ``) section.

        The ``## `` marker is removed, so each section chunk starts with its
        heading text. Any text before the first section, such as the document
        title, is returned as the first chunk.

        Args:
            document_text: The full Markdown document.

        Returns:
            The chunks, in document order. A document with no level-2
            sections is returned as a single chunk.
        """
        return re.split(self.SECTION_PATTERN, document_text)
