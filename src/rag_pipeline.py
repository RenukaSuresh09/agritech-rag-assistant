import os
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Initialize once, reused across the app
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")
chroma_client = chromadb.PersistentClient(path=chroma_path)
collection = chroma_client.get_or_create_collection(name="agritech_10k_filings")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def search(query, n_results=8, company_filter=None):
    query_embedding = embedding_model.encode([query]).tolist()
    where_filter = {"company": company_filter} if company_filter else None
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        where=where_filter
    )
    return results


def ask_question(query, n_results=8, company_filter=None):
    search_results = search(query, n_results=n_results, company_filter=company_filter)
    retrieved_chunks = search_results["documents"][0]
    retrieved_metadata = search_results["metadatas"][0]

    context_parts = []
    for i, (chunk, meta) in enumerate(zip(retrieved_chunks, retrieved_metadata)):
        context_parts.append(f"[Source {i+1}: {meta['company'].upper()} 10-K, {meta['date']}]\n{chunk}")
    context = "\n\n".join(context_parts)

    prompt = f"""You are a financial analyst assistant. Answer the question using ONLY the information in the context below.
If the context doesn't contain enough information to answer, say so clearly - do not make up information.
When you use information from a source, cite it like this: [Source X].

Context:
{context}

Question: {query}

Answer:"""

    response = gemini_client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    unique_sources = list({(m['company'], m['date']) for m in retrieved_metadata})
    return response.text, unique_sources