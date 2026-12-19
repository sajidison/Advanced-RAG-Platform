import chromadb

from app.config import settings
from app.embeddings import embedding_model


client = chromadb.PersistentClient(
    path=settings.VECTOR_DB_PATH
)

collection = client.get_or_create_collection(
    name=settings.COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def add_documents(
    chunks: list[str],
    metadatas: list[dict],
    ids: list[str]
):
    vectors = embedding_model.encode(chunks)

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=vectors,
        metadatas=metadatas
    )


def semantic_search(query: str, top_k: int = 10):

    vector = embedding_model.encode([query])[0]

    results = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, collection.count())
    )

    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    return [
        {
            "text": doc,
            "metadata": metadata,
            "score": 1 - distance
        }
        for doc, metadata, distance
        in zip(documents, metadatas, distances)
    ]
