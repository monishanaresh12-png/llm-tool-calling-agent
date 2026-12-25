
import json
import hashlib
import numpy as np
from pathlib import Path
from fastembed import TextEmbedding


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).parent
CACHE_FILE = BASE_DIR / "embedding_cache.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = TextEmbedding(model_name=MODEL_NAME)


# ==========================================
# TEXT CHUNKING
# ==========================================

def chunk_text(text, chunk_size=250, overlap=40):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# LOAD AND SAVE CACHE
# ==========================================

def load_cache():

    if CACHE_FILE.exists():

        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    return {}


def save_cache(cache):

    with open(CACHE_FILE, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2)


# ==========================================
# LOAD POLICY DOCUMENTS
# ==========================================

def load_policy_documents():

    documents = []

    for file_path in BASE_DIR.glob("*_policy.txt"):

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(text)

        for index, chunk in enumerate(chunks):

            documents.append({
                "source": file_path.name,
                "chunk_id": f"{file_path.stem}_{index + 1}",
                "text": chunk
            })

    return documents


# ==========================================
# BUILD KNOWLEDGE BASE
# ==========================================

def build_knowledge_base():

    documents = load_policy_documents()
    cache = load_cache()

    new_chunks = []

    for document in documents:

        chunk = document["text"]

        chunk_hash = hashlib.sha256(
            chunk.encode("utf-8")
        ).hexdigest()

        document["hash"] = chunk_hash

        if chunk_hash not in cache:
            new_chunks.append(document)

    if new_chunks:

        print(f"Embedding {len(new_chunks)} new chunks...")

        embeddings = list(
            model.embed([doc["text"] for doc in new_chunks])
        )

        for document, embedding in zip(new_chunks, embeddings):

            cache[document["hash"]] = embedding.tolist()

    for document in documents:

        document["embedding"] = cache[document["hash"]]

    save_cache(cache)

    print(f"\nKnowledge base ready: {len(documents)} chunks loaded.")
    print(f"Cached embeddings: {len(cache)}")

    return documents


# ==========================================
# COSINE SIMILARITY
# ==========================================

def cosine_similarity(vector_a, vector_b):

    a = np.array(vector_a)
    b = np.array(vector_b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# ==========================================
# SEARCH POLICY DOCUMENTS
# ==========================================

def search_policy_docs(query, top_k=3):

    documents = build_knowledge_base()

    query_embedding = list(model.embed([query]))[0]

    results = []

    for document in documents:

        score = cosine_similarity(
            query_embedding,
            document["embedding"]
        )

        results.append({
            "source": document["source"],
            "chunk_id": document["chunk_id"],
            "text": document["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# ==========================================
# TEST KNOWLEDGE BASE
# ==========================================

if __name__ == "__main__":

    knowledge_base = build_knowledge_base()

    print("\nTesting missing-policy retrieval...")

    query = "What is the product warranty period?"

    print(f"\nSearch Query: {query}")

    results = search_policy_docs(query, top_k=3)

    for result in results:

        print("\nSource:", result["source"])
        print("Chunk:", result["chunk_id"])
        print("Similarity:", round(result["score"], 4))
        print("Content:", result["text"])

    print("\nMissing-policy test completed.")
