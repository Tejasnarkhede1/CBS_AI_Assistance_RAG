import os

# <--- NEW: Suppress TensorFlow/OneDNN logs (Must be before other imports) --->
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
# <--- END NEW --->

import multiprocessing
from contextlib import asynccontextmanager  # <--- NEW: Import for Lifespan
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_community.llms import Ollama
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import PromptTemplate

# <--- NEW: Imports for Evaluation --->
import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
# <--- END NEW --->

load_dotenv()

DB_PATH = "vectorstores/db/"

# --- DATA MODELS ---
class Question(BaseModel):
    query: str

class Answer(BaseModel):
    answer: str
    source_documents: list[str]

# <--- NEW: Data Models for Evaluation --->
class EvaluationRequest(BaseModel):
    query: str
    ground_truth: str  # The correct answer (Golden Answer)

class EvaluationResult(BaseModel):
    query: str
    generated_answer: str
    ground_truth: str
    latency_seconds: float
    context_relevance_score: float 
    answer_similarity_score: float 
# <--- END NEW --->

# Global variables
qa_chain = None
eval_embeddings = None 

# <--- NEW: LIFESPAN CONTEXT MANAGER (Replaces @app.on_event) --->
@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP LOGIC ---
    global qa_chain
    global eval_embeddings 
    print("Loading resources for the RAG chain...")

    # Embeddings (Ollama)
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )
    
    # Save embeddings globally for evaluation logic
    eval_embeddings = embeddings 

    # Load vector DB
    db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
    )

    # Retriever Strategy (MMR)
    retriever = db.as_retriever(
        search_type="mmr", 
        search_kwargs={"k": 5, "fetch_k": 10}
    ) 

    # LLM Setup
    llm = Ollama(
        model="llama3.2:3b",  
        temperature=0.1,     
        num_predict=256,   
        keep_alive=-1,      
        num_thread=multiprocessing.cpu_count(), 
        num_ctx=2048 
    )

    # Prompt
    template = """You are a Business Analyst Assistant. Use the following pieces of context from a Functional Specification Document (FSD) to answer the question.

    Context:
    {context}

    Question: {question}

    **Strict Instructions:**
    1. Answer strictly based on the context provided.
    2. If the context contains multiple topics, ONLY use the parts directly relevant to the Question.
    3. Ignore details in the context (like specific calculations or specific GL accounts) if they do not answer the specific Question asked.
    4. Keep the answer professional, concise, and factual.

    Helpful Answer:"""

    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT} 
    )

    print("RAG chain loaded successfully.")
    
    yield  # <--- This separates Startup from Shutdown
    
    # --- SHUTDOWN LOGIC (Optional) ---
    print("Shutting down API...")
    qa_chain = None
# <--- END NEW --->

# <--- MODIFIED: Pass lifespan to FastAPI app --->
app = FastAPI(
    title="CBS-Assist Lite API",
    description="AI-Powered Knowledge Assistant",
    version="1.0.0",
    lifespan=lifespan # <--- Link the new lifespan function here
)

@app.get("/")
def read_root():
    return {"message": "CBS-Assist Lite API is running"}

@app.post("/ask", response_model=Answer)
def ask_question(question: Question):
    if qa_chain is None:
        return {"error": "Chain not initialized"}, 503

    result = qa_chain.invoke({"query": question.query})

    answer = result.get("result", "")
    source_docs = [doc.page_content for doc in result.get("source_documents", [])]

    return {"answer": answer, "source_documents": source_docs}

# <--- NEW: Evaluation Endpoint --->
@app.post("/evaluate", response_model=EvaluationResult)
def evaluate_model(request: EvaluationRequest):
    """
    Runs the query, measures time, and calculates similarity scores.
    """
    if qa_chain is None or eval_embeddings is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    # 1. Measure Latency (Performance Metric)
    start_time = time.time()
    
    # Run the standard pipeline
    result = qa_chain.invoke({"query": request.query})
    generated_text = result.get("result", "")
    
    # Combine all retrieved docs into one string for comparison
    source_docs = result.get("source_documents", [])
    retrieved_context_text = " ".join([doc.page_content for doc in source_docs])
    
    end_time = time.time()
    latency = round(end_time - start_time, 2)

    # 2. Calculate Metrics using Embeddings (Cosine Similarity)
    try:
        vectors = eval_embeddings.embed_documents([
            request.query,          # Index 0
            retrieved_context_text, # Index 1
            generated_text,         # Index 2
            request.ground_truth    # Index 3
        ])

        # A. Context Relevance Score
        context_relevance = cosine_similarity([vectors[0]], [vectors[1]])[0][0]

        # B. Answer Similarity Score
        answer_similarity = cosine_similarity([vectors[2]], [vectors[3]])[0][0]

    except Exception as e:
        print(f"Error calculating metrics: {e}")
        context_relevance = 0.0
        answer_similarity = 0.0

    return {
        "query": request.query,
        "generated_answer": generated_text,
        "ground_truth": request.ground_truth,
        "latency_seconds": latency,
        "context_relevance_score": round(float(context_relevance), 4),
        "answer_similarity_score": round(float(answer_similarity), 4)
    }
# <--- END NEW --->