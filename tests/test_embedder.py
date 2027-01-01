
import pytest

from src.embeddings import embedder as embedder_module
from src.embeddings.embedder import (
    Embedder,
    EmbeddingModelError,
    EmbeddingGenerationError,
)


class FakeArray:
    """Simulates the output of a real embedding model."""

    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeModel:
    """Simulates SentenceTransformer."""

    def encode(self, texts, **kwargs):
        return FakeArray([[0.1] * 384 for _ in texts])


@pytest.fixture
def embedder(monkeypatch):
    """Creates an Embedder using a fake model."""

    monkeypatch.setattr(
        embedder_module,
        "SentenceTransformer",
        lambda model_name: FakeModel()
    )

    return Embedder()


def test_model_initialization(embedder):
    assert embedder.model is not None


def test_generate_single_embedding(embedder):
    result = embedder.generate_embedding("Hello AI")

    assert isinstance(result, list)
    assert len(result) == 384


def test_generate_multiple_embeddings(embedder):
    texts = ["Hello AI", "Machine Learning"]

    result = embedder.generate_embeddings(texts)

    assert len(result) == 2
    assert all(len(vector) == 384 for vector in result)


def test_empty_text_raises_error(embedder):
    with pytest.raises(ValueError):
        embedder.generate_embedding("")


def test_whitespace_text_raises_error(embedder):
    with pytest.raises(ValueError):
        embedder.generate_embedding("   ")


def test_non_string_text_raises_error(embedder):
    with pytest.raises(ValueError):
        embedder.generate_embedding(123)


def test_empty_text_list_raises_error(embedder):
    with pytest.raises(ValueError):
        embedder.generate_embeddings([])


def test_invalid_text_list_raises_error(embedder):
    with pytest.raises(ValueError):
        embedder.generate_embeddings("Hello AI")


def test_model_loading_failure(monkeypatch):
    def fail_loading(model_name):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        embedder_module,
        "SentenceTransformer",
        fail_loading
    )

    with pytest.raises(EmbeddingModelError):
        Embedder()


def test_embedding_generation_failure(monkeypatch):
    class BrokenModel:
        def encode(self, texts, **kwargs):
            raise RuntimeError("Encoding failed")

    monkeypatch.setattr(
        embedder_module,
        "SentenceTransformer",
        lambda model_name: BrokenModel()
    )

    model = Embedder()

    with pytest.raises(EmbeddingGenerationError):
        model.generate_embedding("Hello AI")
