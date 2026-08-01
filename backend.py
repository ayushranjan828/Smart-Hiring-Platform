import os
import glob
from typing import List, Dict, Any
from dotenv import load_dotenv
from pypdf import PdfReader
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
import chromadb
from chromadb import EmbeddingFunction, Documents, Embeddings
from mistralai.client import Mistral

# Load environment variables
load_dotenv()
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

if not MISTRAL_API_KEY:
    raise ValueError("MISTRAL_API_KEY is missing in .env file.")

# Initialize Mistral Client
mistral_client = Mistral(api_key=MISTRAL_API_KEY)

# Custom ChromaDB Embedding Function using Mistral API
class MistralEmbedFn(EmbeddingFunction):
    def __call__(self, input: Documents) -> Embeddings:
        response = mistral_client.embeddings.create(
            model="mistral-embed",
            inputs=input
        )
        return [item.embedding for item in response.data]

# Initialize Persistent ChromaDB Client
chroma_client = chromadb.PersistentClient(path="./vectorstore")
embed_fn = MistralEmbedFn()

collection = chroma_client.get_or_create_collection(
    name="resumes",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"}
)

app = FastAPI(title="TalentAI Smart Hiring Backend")

@app.get("/")
def root():
    """Simple health-style landing page for the deployed API."""
    return {
        "message": "TalentAI Smart Hiring API is running",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
def health_check():
    """Health check endpoint for deployment platforms."""
    return {"status": "ok"}

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)

# --- Helper Functions ---
def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text.strip()

def ingest_resumes_from_data_folder():
    pdf_files = glob.glob("data/*.pdf")
    documents = []
    ids = []
    metadatas = []

    for file_path in pdf_files:
        filename = os.path.basename(file_path)
        text = extract_text_from_pdf(file_path)
        if text:
            documents.append(text)
            ids.append(filename)
            metadatas.append({"filename": filename, "source": file_path})
    
    if documents:
        collection.upsert(
            documents=documents,
            ids=ids,
            metadatas=metadatas
        )
    return len(documents)

# --- Pydantic Request Models ---
class MatchRequest(BaseModel):
    job_description: str
    top_k: int = 5

class ChatRequest(BaseModel):
    question: str
    candidate_id: str = None

# --- API Endpoints ---

@app.on_event("startup")
def startup_event():
    count = ingest_resumes_from_data_folder()
    print(f"Startup complete: Indexed {count} resumes from data/ folder into ChromaDB.")

@app.post("/index-resumes")
def reindex_resumes():
    """Trigger manual re-indexing of PDFs in the data folder."""
    count = ingest_resumes_from_data_folder()
    return {"status": "success", "indexed_count": count}

@app.get("/candidates")
def list_candidates():
    """Get list of indexed candidate resumes."""
    results = collection.get()
    return {"candidates": results["ids"]}

@app.post("/match-candidates")
def match_candidates(req: MatchRequest):
    """Rank candidates against a provided job description."""
    results = collection.query(
        query_texts=[req.job_description],
        n_results=req.top_k
    )
    
    formatted_results = []
    if results["ids"] and len(results["ids"][0]) > 0:
        for i in range(len(results["ids"][0])):
            cid = results["ids"][0][i]
            dist = results["distances"][0][i]
            doc = results["documents"][0][i]
            # Convert cosine distance to match percentage score
            match_score = round(max(0.0, (1.0 - dist)) * 100, 2)
            
            formatted_results.append({
                "candidate_id": cid,
                "match_score": match_score,
                "snippet": doc[:300] + "..."
            })
            
    return {"matches": formatted_results}

@app.post("/candidate-summary")
def get_candidate_summary(candidate_id: str):
    """Generate an AI executive summary for a specific candidate."""
    result = collection.get(ids=[candidate_id])
    if not result["documents"]:
        raise HTTPException(status_code=404, detail="Candidate not found")
        
    resume_text = result["documents"][0]
    
    prompt = f"""
    You are an expert HR AI Assitant. Summarize the following candidate resume:
    1. Key Skills & Expertise
    2. Total Estimated Years of Experience
    3. Notable Roles/Achievements
    4. Strengths & Potential Gaps

    Resume Text:
    {resume_text}
    """
    
    response = mistral_client.chat.complete(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {"candidate_id": candidate_id, "summary": response.choices[0].message.content}

@app.post("/chat")
def recruiter_chat(req: ChatRequest):
    """RAG-powered chatbot for recruiter queries."""
    context = ""
    if req.candidate_id:
        res = collection.get(ids=[req.candidate_id])
        if res["documents"]:
            context = f"Selected Candidate Resume ({req.candidate_id}):\n" + res["documents"][0]
    else:
        # Search relevant candidates based on query
        res = collection.query(query_texts=[req.question], n_results=3)
        if res["documents"] and len(res["documents"][0]) > 0:
            context = "Relevant Resumes Context:\n" + "\n---\n".join(res["documents"][0])

    prompt = f"""
    You are TalentAI, an intelligent Recruiter Assistant. Answer the recruiter's question using the provided resume context.
    If the answer isn't directly in the context, synthesize the best possible insight professionally.

    Context:
    {context}

    Recruiter Question: {req.question}
    """

    response = mistral_client.chat.complete(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": prompt}]
    )

    return {"answer": response.choices[0].message.content}