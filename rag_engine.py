import os
import faiss
import numpy as np
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Globals to hold our index and documents in memory
DB_INDEX = None
DOCUMENT_CHUNKS = []

def initialize_knowledge_base(data_file_path="gardening_data.txt", client=None):
    """Reads local data, generates text embeddings using Gemini, and loads them into FAISS."""
    global DB_INDEX, DOCUMENT_CHUNKS
    
    # Use the passed Streamlit client, or fallback to a local default if none given
    if client is None:
        client = genai.Client()

    if not os.path.exists(data_file_path):
        print(f"Warning: {data_file_path} not found. RAG will be empty.")
        return

    # Clear previous chunks to avoid duplication on re-runs
    DOCUMENT_CHUNKS = []
    
    with open(data_file_path, "r", encoding="utf-8") as f:
        text = f.read()
        # Simple paragraph splitting
        DOCUMENT_CHUNKS = [p.strip() for p in text.split("\n\n") if p.strip()]

    if not DOCUMENT_CHUNKS:
        return

    embeddings = []
    for chunk in DOCUMENT_CHUNKS:
        try:
            # Uses the correctly authenticated client instance
            response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=chunk
            )
            embeddings.append(response.embeddings[0].values)
        except Exception as e:
            print(f"Embedding error for chunk: {e}")
            continue

    if embeddings:
        dimension = len(embeddings[0])
        DB_INDEX = faiss.IndexFlatL2(dimension)
        DB_INDEX.add(np.array(embeddings).astype("float32"))

def retrieve_relevant_context(query, k=2, client=None):
    """Finds the most relevant text chunks matching the user query."""
    global DB_INDEX, DOCUMENT_CHUNKS
    
    if DB_INDEX is None or not DOCUMENT_CHUNKS:
        return ""
        
    if client is None:
        client = genai.Client()

    try:
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=query
        )
        query_embedding = np.array([response.embeddings[0].values]).astype("float32")
        distances, indices = DB_INDEX.search(query_embedding, k)
        
        results = []
        for idx in indices[0]:
            if 0 <= idx < len(DOCUMENT_CHUNKS):
                results.append(DOCUMENT_CHUNKS[idx])
        return "\n".join(results)
    except Exception as e:
        print(f"Retrieval error: {e}")
        return ""