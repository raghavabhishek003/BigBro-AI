
import pytest

from src.memory.vector_store import VectorStore, VectorStoreError


@pytest.fixture
def vector_store(tmp_path):
    """Creates an isolated temporary ChromaDB database."""

    return VectorStore(
        persist_directory=str(tmp_path / "test_chroma_db"),
        collection_name="test_documents",
    )


@pytest.fixture
def sample_data():
    return {
        "ids": ["doc1", "doc2"],
        "documents": [
            "Artificial Intelligence helps computers learn.",
            "Python is a popular programming language.",
        ],
        "embeddings": [
            [0.1, 0.2, 0.3],
            [0.9, 0.8, 0.7],
        ],
        "metadatas": [
            {"filename": "ai.pdf", "page": 1},
            {"filename": "python.pdf", "page": 2},
        ],
    }


def test_database_initialization(vector_store):
    assert vector_store.count() == 0


def test_add_documents(vector_store, sample_data):
    vector_store.add_documents(**sample_data)

    assert vector_store.count() == 2


def test_search_documents(vector_store, sample_data):
    vector_store.add_documents(**sample_data)

    results = vector_store.search(
        query_embedding=[0.1, 0.2, 0.3],
        n_results=2,
    )

    assert len(results) == 2
    assert results[0]["document"] == sample_data["documents"][0]
    assert results[0]["id"] == "doc1"


def test_search_returns_metadata(vector_store, sample_data):
    vector_store.add_documents(**sample_data)

    results = vector_store.search(
        query_embedding=[0.1, 0.2, 0.3],
    )

    assert results[0]["metadata"]["filename"] == "ai.pdf"


def test_search_empty_database(vector_store):
    results = vector_store.search([0.1, 0.2, 0.3])

    assert results == []


def test_delete_documents(vector_store, sample_data):
    vector_store.add_documents(**sample_data)

    vector_store.delete(["doc1"])

    assert vector_store.count() == 1


def test_persistence(tmp_path, sample_data):
    database_path = str(tmp_path / "persistent_db")

    first_store = VectorStore(
        persist_directory=database_path,
        collection_name="persistent_test",
    )

    first_store.add_documents(**sample_data)

    second_store = VectorStore(
        persist_directory=database_path,
        collection_name="persistent_test",
    )

    assert second_store.count() == 2


def test_empty_ids_raise_error(vector_store):
    with pytest.raises(ValueError):
        vector_store.add_documents(
            ids=[],
            documents=["Hello"],
            embeddings=[[0.1, 0.2]],
        )


def test_mismatched_lengths_raise_error(vector_store):
    with pytest.raises(ValueError):
        vector_store.add_documents(
            ids=["doc1"],
            documents=["Hello", "World"],
            embeddings=[[0.1, 0.2]],
        )


def test_empty_search_embedding_raises_error(vector_store):
    with pytest.raises(ValueError):
        vector_store.search([])


def test_invalid_search_count_raises_error(vector_store):
    with pytest.raises(ValueError):
        vector_store.search([0.1, 0.2], n_results=0)


def test_invalid_delete_ids_raise_error(vector_store):
    with pytest.raises(ValueError):
        vector_store.delete([])


def test_get_existing_ids(vector_store, sample_data):
    vector_store.add_documents(**sample_data)

    existing = vector_store.get_existing_ids(["doc1", "missing_doc"])

    assert existing == {"doc1"}
    assert vector_store.get_existing_ids([]) == set()
