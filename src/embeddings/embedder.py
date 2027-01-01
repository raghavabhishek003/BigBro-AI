
from sentence_transformers import SentenceTransformer


class EmbeddingModelError(Exception):
    """Raised when the embedding model cannot be loaded."""


class EmbeddingGenerationError(Exception):
    """Raised when text embeddings cannot be generated."""


class Embedder:
    """
    Generates numerical embeddings from text using Sentence Transformers.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name

        try:
            self.model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingModelError(
                f"Could not load embedding model: {model_name}"
            ) from exc

    @staticmethod
    def _validate_text(text: str) -> None:
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        if not text.strip():
            raise ValueError("Text cannot be empty.")

    def generate_embedding(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""

        self._validate_text(text)

        return self.generate_embeddings([text])[0]

    def generate_embeddings(
        self, texts: list[str]
    ) -> list[list[float]]:
        """Generate embeddings for multiple text chunks."""

        if not isinstance(texts, list):
            raise ValueError("Texts must be provided as a list.")

        if not texts:
            raise ValueError("Texts list cannot be empty.")

        for text in texts:
            self._validate_text(text)

        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            return embeddings.tolist()

        except Exception as exc:
            raise EmbeddingGenerationError(
                "Failed to generate text embeddings."
            ) from exc
