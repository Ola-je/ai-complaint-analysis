from sentence_transformers import SentenceTransformer
import numpy as np

def embed(documents):
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    texts = [doc.page_content for doc in documents]
    embeddings = model.encode(texts, show_progress_bar = True)

    chunk_data = []

    for i, doc in enumerate(documents):
        chunk_data.append({
            "embedding": embeddings[i],
            "metadata": doc.metadata,
            "text": doc.page_content
        })

    print(embeddings.shape)
    print(embeddings[0])

    similarity = np.dot(embeddings[0], embeddings[1]) / (
    np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]))

    print(f"Cosine similarity between chunk 0 and 1: {similarity:.4f}")

    return chunk_data
