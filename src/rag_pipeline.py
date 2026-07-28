import os
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
from dotenv import load_dotenv

load_dotenv()

# ---------- Paths (work whether run from notebooks/ or from project root) ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw")

# ---------- Initialize once, reused across the app ----------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="agritech_10k_filings")

gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    # Streamlit Cloud stores secrets differently than a local .env file
    try:
        import streamlit as st
        gemini_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

gemini_client = genai.Client(api_key=gemini_key)


def build_vector_store_if_empty():
    """
    If the Chroma collection is empty (e.g. fresh deployment where chroma_db/
    wasn't committed to git), rebuild it from the raw filing text files that
    ARE committed to git (data/raw/*.txt).
    """
    if collection.count() > 0:
        return  # already built, nothing to do

    print("Vector store is empty — rebuilding from data/raw/ ...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []
    for filename in os.listdir(RAW_DATA_PATH):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(RAW_DATA_PATH, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        company = filename.split("_")[0]
        date = filename.replace(".txt", "").split("_", 1)[1]

        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "company": company,
                "date": date,
                "chunk_id": f"{company}_{date}_{i}",
                "text": chunk
            })

    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]
        ids = [c["chunk_id"] for c in batch]
        metadatas = [{"company": c["company"], "date": c["date"]} for c in batch]
        embeddings = embedding_model.encode(texts).tolist()
        collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    print(f"Vector store rebuilt: {collection.count()} chunks indexed.")


# Run the check once at import time
build_vector_store_if_empty()


def search(query, n_results=8, company_filter=None):
    query_embedding = embedding_model.encode([query]).tolist()
    where_filter = {"company": company_filter} if company_filter else None
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        where=where_filter
    )
    return results


def generate_with_retry(model, contents, max_retries=3):
    import time
    for attempt in range(max_retries):
        try:
            return gemini_client.models.generate_content(model=model, contents=contents)
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                raise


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

    response = generate_with_retry("gemini-flash-latest", prompt)

    unique_sources = list({(m['company'], m['date']) for m in retrieved_metadata})
    return response.text, unique_sources
