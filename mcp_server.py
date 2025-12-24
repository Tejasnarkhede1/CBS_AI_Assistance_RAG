import os
from mcp.server.fastmcp import FastMCP
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# --- CONFIGURATION ---
DB_PATH = "vectorstores/db/"
EMBEDDING_MODEL = "nomic-embed-text"

# Initialize the MCP Server
# This creates a lightweight server compliant with the Anthropic MCP standard
mcp = FastMCP("CBS-Assist-Data-Layer")

def get_db():
    """Helper to load the DB on demand"""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)

@mcp.tool()
def search_fsd_documents(query: str) -> str:
    """
    Search the Functional Specification Document (FSD) for banking policies.
    Use this tool when the user asks about account rules, logic, or definitions.
    
    Args:
        query: The search string to find relevant context.
    """
    print(f"MCP Server: Received query -> '{query}'")
    
    db = get_db()
    
    # Using MMR to get diverse results
    retriever = db.as_retriever(
        search_type="mmr", 
        search_kwargs={"k": 5, "fetch_k": 10}
    )
    
    docs = retriever.invoke(query)
    
    # Formatting the output for the Agent
    results = [f"Source: Page {doc.metadata.get('page', '?')}\nContent: {doc.page_content}" for doc in docs]
    return "\n\n".join(results)

if __name__ == "__main__":
    # Runs the server on stdio (standard input/output) or SSE
    print("Starting MCP Server...")
    mcp.run()