from chromadb import PersistentClient

def vector_indexing(chunk_data):
    client = PersistentClient(path="vector_store/")
    collection = client.create_collection(name="complaints")

    print('indexing')
    for i, chunk in enumerate(chunk_data):
        collection.add(
            documents = [chunk["text"]],
            embeddings = [chunk["embedding"]],
            metadatas = [chunk["metadata"]],
            ids = [str(i)]
        )

    print(collection.count())