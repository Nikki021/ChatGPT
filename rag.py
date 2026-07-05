from pathlib import Path
from typing import List
from dotenv import load_dotenv
import os
import certifi

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pypdf import PdfReader
import docx2txt

Path("uploads").mkdir(exist_ok=True)
Path("chroma_db").mkdir(exist_ok=True)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vectorstore = Chroma(
    collection_name="agentic_chatbot_docs",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)


def read_file_text(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""
            text += "\n"
        
        return text
    
    elif suffix == ".docx":
        return docx2txt.process(file_path)
    
    elif suffix in [".txt", ".md", ".csv", ".py"]:
        return path.read_text(encoding="utf-8", errors="ignore")
    
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Upload either PDF, DOCX, TXT, MD, CSV, or PY files.")
    

def add_document_to_rag(file_path: str, thread_id: str) -> str:
    """
    Add a document to the RAG vector store.
    """
    text = read_file_text(file_path)

    if not text.strip():
        return f"Document '{file_path}' is empty or could not be read. Please check the file."

    # Split the text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150
    )
    chunks = text_splitter.split_text(text)

    # Create Document objects with metadata
    documents: List[Document] = [
        Document(
            page_content=chunk,
            metadata={"source": Path(file_path).name, "thread_id": thread_id}
        )
        for chunk in chunks
    ]

    # Add documents to the vector store
    vectorstore.add_documents(documents)
    
    return {
        "filename": Path(file_path).name,
        "chunks": len(documents)
    }

def retrieve_from_rag(query: str, thread_id: str, k: int = 4) -> str:
    docs = vectorstore.similarity_search(
        query=query,
        k=k,
        filter={"thread_id": thread_id}
    )

    if not docs:
        return "No relevant information found in the uploaded documents."
    
    results = []

    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "uploaded document")
        results.append(
            f"[Source {i}: {source}]\n{doc.page_content}"
        )
    
    return "\n\n".join(results)