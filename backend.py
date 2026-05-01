import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List

from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings
from langchain_groq import ChatGroq

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

# ---------------------------
# Load API Keys securely
# ---------------------------
groq_api_key = os.getenv("GROQ_API_KEY")
hf_token = os.getenv("HUGGINGFACEHUB_API_KEY")

if not groq_api_key:
    raise ValueError("❌ GROQ_API_KEY not found in environment variables")

if not hf_token:
    raise ValueError("❌ HUGGINGFACEHUB_API_KEY not found in environment variables")


# ---------------------------
# Load embedding model once
# ---------------------------

embeddings = HuggingFaceInferenceAPIEmbeddings(
    api_key=hf_token,
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

VECTOR_PATH = "indexes"
vectorstore = None


# ---------------------------
# Request Model
# ---------------------------
class QuestionRequest(BaseModel):
    question: str


# ---------------------------
# Extract PDF text
# ---------------------------
def get_pdf_text(pdf_files):
    text = ""

    for file in pdf_files:
        pdf_reader = PdfReader(file.file)

        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        file.file.close()

    return text


# ---------------------------
# Split text into chunks
# ---------------------------
def get_text_chunks(text):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_text(text)


# ---------------------------
# Save / Update vectorstore
# ---------------------------
def save_vectorstore(chunks):
    global vectorstore

    if os.path.exists(os.path.join(VECTOR_PATH, "index.faiss")):
        vectorstore = FAISS.load_local(
            VECTOR_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        vectorstore.add_texts(chunks)
    else:
        vectorstore = FAISS.from_texts(
            texts=chunks,
            embedding=embeddings
        )

    os.makedirs(VECTOR_PATH, exist_ok=True)
    vectorstore.save_local(VECTOR_PATH)


# ---------------------------
# Load vectorstore on startup
# ---------------------------
@app.on_event("startup")
def load_vectors():
    global vectorstore

    if os.path.exists(os.path.join(VECTOR_PATH, "index.faiss")):
        vectorstore = FAISS.load_local(
            VECTOR_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        print("✅ Vectorstore loaded")
    else:
        print("⚠️ No vectorstore found. Upload PDFs first.")


# ---------------------------
# Upload PDFs
# ---------------------------
@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(..., description="Upload PDF files")):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    text = get_pdf_text(files)
    chunks = get_text_chunks(text)

    save_vectorstore(chunks)

    return {"message": "PDFs processed successfully"}


# ---------------------------
# Ask Question
# ---------------------------
@app.post("/ask")
def ask_question(req: QuestionRequest):
    global vectorstore

    if vectorstore is None:
        raise HTTPException(status_code=400, detail="Upload PDFs first")

    docs = vectorstore.similarity_search(req.question, k=2)

    context = "\n\n".join([doc.page_content for doc in docs])
    context = context[:2000]

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant"
    )

    prompt = f"""
Use the context below to answer the question clearly and briefly.

Context:
{context}

Question:
{req.question}
"""

    response = llm.invoke(prompt)

    return {"answer": response.content}


# ---------------------------
# Root endpoint
# ---------------------------
@app.get("/")
def home():
    return {"message": "Chat with PDF Backend Running 🚀"}