
import chromadb


class VectorStoreError(Exception):
    """Raised when a vector database operation fails."""


class VectorStore:
    """
    Manages document embeddings using persistent ChromaDB storage.
    """

    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        collection_name: str = "bigbro_ai_documents",
    ):
        try:
            self.client = chromadb.PersistentClient(
                path=persist_directory
            )

            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )

        except Exception as exc:
            raise VectorStoreError(
                "Failed to initialize ChromaDB."
            ) from exc

    @staticmethod
    def _validate_documents(ids, documents, embeddings, metadatas):
        if not isinstance(ids, list) or not ids:
            raise ValueError("IDs must be a non-empty list.")

        if not isinstance(documents, list) or not documents:
            raise ValueError("Documents must be a non-empty list.")

        if not isinstance(embeddings, list) or not embeddings:
            raise ValueError("Embeddings must be a non-empty list.")

        if len(ids) != len(documents) or len(ids) != len(embeddings):
            raise ValueError(
                "IDs, documents and embeddings must have equal lengths."
            )

        if len(set(ids)) != len(ids):
            raise ValueError("Document IDs must be unique.")

        if any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("Every ID must be a non-empty string.")

        if any(
            not isinstance(item, str) or not item.strip()
            for item in documents
        ):
            raise ValueError("Every document must be a non-empty string.")

        dimensions = None

        for embedding in embeddings:
            if not isinstance(embedding, list) or not embedding:
                raise ValueError("Every embedding must be a non-empty list.")

            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                for value in embedding
            ):
                raise ValueError("Embeddings must contain numeric values.")

            if dimensions is None:
                dimensions = len(embedding)
            elif len(embedding) != dimensions:
                raise ValueError("All embeddings must have equal dimensions.")

        if metadatas is not None:
            if not isinstance(metadatas, list):
                raise ValueError("Metadatas must be a list.")

            if len(metadatas) != len(ids):
                raise ValueError(
                    "Metadata count must match document count."
                )

            for metadata in metadatas:
                if not isinstance(metadata, dict):
                    raise ValueError("Each metadata entry must be a dictionary.")

                for key, value in metadata.items():
                    if not isinstance(key, str) or not key:
                        raise ValueError("Metadata keys must be non-empty strings.")

                    if not isinstance(value, (str, int, float, bool)):
                        raise ValueError(
                            "Metadata values must be strings, numbers or booleans."
                        )

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict] | None = None,
    ) -> None:
        """Store document chunks and their embeddings."""

        self._validate_documents(ids, documents, embeddings, metadatas)

        try:
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        except Exception as exc:
            raise VectorStoreError(
                "Failed to store documents in ChromaDB."
            ) from exc

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict]:
        """Find the most similar document chunks."""

        if not isinstance(query_embedding, list) or not query_embedding:
            raise ValueError("Query embedding must be a non-empty list.")

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            for value in query_embedding
        ):
            raise ValueError("Query embedding must contain numeric values.")

        if isinstance(n_results, bool) or not isinstance(n_results, int) or n_results <= 0:
            raise ValueError("n_results must be a positive integer.")

        try:
            total = self.collection.count()

            if total == 0:
                return []

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, total),
                include=["documents", "metadatas", "distances"],
            )

            matches = []

            for index, document_id in enumerate(results["ids"][0]):
                matches.append({
                    "id": document_id,
                    "document": results["documents"][0][index],
                    "metadata": results["metadatas"][0][index],
                    "distance": results["distances"][0][index],
                })

            return matches

        except Exception as exc:
            raise VectorStoreError(
                "Failed to search ChromaDB."
            ) from exc

    def delete(self, ids: list[str]) -> None:
        """Delete document chunks by their IDs."""

        if not isinstance(ids, list) or not ids:
            raise ValueError("IDs must be a non-empty list.")

        if any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("Every ID must be a non-empty string.")

        try:
            self.collection.delete(ids=ids)

        except Exception as exc:
            raise VectorStoreError(
                "Failed to delete documents from ChromaDB."
            ) from exc

    def get_existing_ids(self, ids: list[str]) -> set[str]:
        """Return the subset of ``ids`` that already exist in the collection."""

        if not isinstance(ids, list):
            raise ValueError("IDs must be provided as a list.")

        if not ids:
            return set()

        try:
            existing = self.collection.get(ids=ids, include=[])
            return set(existing.get("ids") or [])

        except Exception as exc:
            raise VectorStoreError(
                "Failed to check existing document IDs in ChromaDB."
            ) from exc

    def count(self) -> int:
        """Return the number of stored document chunks."""

        try:
            return self.collection.count()

        except Exception as exc:
            raise VectorStoreError(
                "Failed to count stored documents."
            ) from exc
