import os
import shutil
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


# --- CONFIGURATION ---
# Increased chunk size helps keep related logic (like conditions and tables) together
CHUNK_SIZE = 1500  
CHUNK_OVERLAP = 300 

DATA_PATH = "data/LMS_FSD.pdf"
DB_PATH = "vectorstores/db/"

def create_vector_db():
    # 1. Clean up old DB to ensure no conflicts
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    
    # Ensure directory exists
    os.makedirs(DB_PATH, exist_ok=True)

    print(f"Loading {DATA_PATH}...")
    
    # Load document using PyPDFLoader
    loader = PyPDFLoader(DATA_PATH)
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500, 
        chunk_overlap=300,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # Embedding model
    # Using 'nomic-embed-text' provides much better results for PDFs than 'all-minilm'
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text" 
    )

    print("Generating embeddings and storing in ChromaDB...")
    
    # --- THE FIX IS BELOW ---
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,       # <--- Changed from 'embedding_function' to 'embedding'
        persist_directory=DB_PATH
    )

    print("Vector DB created successfully!")

if __name__ == "__main__":
    create_vector_db()