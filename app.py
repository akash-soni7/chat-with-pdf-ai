import streamlit as st
import os
import hashlib
from dotenv import load_dotenv
from PyPDF2 import PdfReader

# Text splitter + Vector DB + Embeddings + Groq LLM
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load API keys from .env file
load_dotenv()


# ---------------------------
# Load embedding model once
# ---------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ---------------------------
# Read text from uploaded PDFs
# ---------------------------
def get_pdf_text(pdf_docs):
    text = ""

    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)

        for page in pdf_reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text


# ---------------------------
# Split text into chunks
# ---------------------------
def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )

    return text_splitter.split_text(text)


# ---------------------------
# Create unique folder for saved vectors
# ---------------------------
def get_user_index_folder(files):
    names = "_".join(sorted([file.name for file in files]))
    key = hashlib.md5(names.encode()).hexdigest()[:10]

    folder_path = os.path.join("indexes", key)
    os.makedirs(folder_path, exist_ok=True)

    return folder_path


# ---------------------------
# Build vector store + save locally
# ---------------------------
def build_vectorstore(pdf_docs):
    raw_text = get_pdf_text(pdf_docs)
    text_chunks = get_text_chunks(raw_text)

    embeddings = load_embeddings()

    vectorstore = FAISS.from_texts(
        texts=text_chunks,
        embedding=embeddings
    )

    folder = get_user_index_folder(pdf_docs)
    vectorstore.save_local(folder)

    return vectorstore, folder


# ---------------------------
# Load saved vector store
# ---------------------------
def load_saved_vectorstore(folder):
    embeddings = load_embeddings()

    return FAISS.load_local(
        folder,
        embeddings,
        allow_dangerous_deserialization=True
    )


# ---------------------------
# Answer question using Groq
# ---------------------------
def answer_question(vectorstore, question):
    # Search relevant chunks
    docs = vectorstore.similarity_search(question, k=3)

    # Merge context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Load Groq model
    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant"
    )

    # Prompt
    prompt = f"""
Use the context below to answer the question clearly and briefly.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)
    return response.content


# ---------------------------
# Main App
# ---------------------------
def main():
    st.set_page_config(
        page_title="Chat with PDF",
        page_icon="📚"
    )

    st.title("Chat with PDF 📚")
    st.caption("Upload PDFs, save embeddings locally, and chat instantly.")

    # Sidebar
    with st.sidebar:
        st.subheader("Upload PDFs")

        pdf_docs = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True
        )

        if st.button("Process PDFs"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF.")
            else:
                with st.spinner("Processing PDFs..."):
                    vectorstore, folder = build_vectorstore(pdf_docs)

                    st.session_state.vectorstore = vectorstore
                    st.session_state.index_folder = folder

                    st.success("PDFs processed successfully!")

        if st.button("Load Last Saved Index"):
            folder = st.session_state.get("index_folder")

            if folder and os.path.exists(folder):
                st.session_state.vectorstore = load_saved_vectorstore(folder)
                st.success("Saved index loaded!")
            else:
                st.info("No saved index found yet.")

    # Question input
    question = st.text_input("Ask a question about your PDFs:")

    # Generate answer
    if question:
        if "vectorstore" not in st.session_state:
            st.warning("Upload and process PDFs first.")
        else:
            with st.spinner("Thinking..."):
                answer = answer_question(
                    st.session_state.vectorstore,
                    question
                )

                st.markdown("### Answer")
                st.write(answer)


# Run app
if __name__ == "__main__":
    main()