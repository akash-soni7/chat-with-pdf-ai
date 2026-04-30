# 📄 Chat with PDF AI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge\&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge\&logo=streamlit)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green?style=for-the-badge)
![FAISS](https://img.shields.io/badge/FAISS-VectorDB-orange?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLM-black?style=for-the-badge)

### 🚀 AI-powered PDF Question Answering Assistant

Upload your PDFs, ask questions in natural language, and get fast, context-aware answers.

</div>

---

## ✨ Features

* 📤 Upload one or multiple PDF files
* 🔎 Extract and split document text intelligently
* 🧠 Create embeddings using Hugging Face models
* 📚 Store vectors using FAISS
* 🤖 Ask questions with Groq LLM
* ⚡ Fast responses with Streamlit UI
* 🔐 API key managed securely with `.env`

---

## 🏗️ Architecture

```text
        +----------------+
        |   User Uploads |
        |     PDF Files  |
        +-------+--------+
                |
                v
        +----------------+
        | Text Extraction|
        |   (PyPDF2)     |
        +-------+--------+
                |
                v
        +----------------+
        | Text Splitting |
        |   LangChain    |
        +-------+--------+
                |
                v
        +----------------+
        |   Embeddings   |
        | SentenceTransf |
        +-------+--------+
                |
                v
        +----------------+
        | FAISS VectorDB |
        +-------+--------+
                |
        User Query |
                v
        +----------------+
        | Similarity     |
        | Retrieval      |
        +-------+--------+
                |
                v
        +----------------+
        | Groq LLM       |
        | Final Answer   |
        +----------------+
```

---

## 🔄 Workflow

1. User uploads PDF files.
2. Text is extracted from PDFs.
3. Large text is split into chunks.
4. Chunks are converted into embeddings.
5. Embeddings are stored in FAISS.
6. User asks a question.
7. Relevant chunks are retrieved.
8. Groq model generates the answer.

---

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **Backend:** Python
* **PDF Parsing:** PyPDF2
* **LLM Framework:** LangChain
* **Embeddings:** Sentence Transformers
* **Vector Store:** FAISS
* **LLM Provider:** Groq (Llama 3.1)

---

## 📂 Project Structure

```bash
chat-with-pdf-ai/
│── app.py
│── requirements.txt
│── .env.example
│── .gitignore
│── README.md
└── indexes/
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/akash-soni7/chat-with-pdf-ai.git
cd chat-with-pdf-ai
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

### 3️⃣ Activate Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Mac/Linux**

```bash
source venv/bin/activate
```

### 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 5️⃣ Add Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

### 6️⃣ Run Application

```bash
streamlit run app.py
```

---

## 📸 Demo Idea

Add screenshots here after running locally.

```md
![App Screenshot](assets/screenshot.png)
```

---

## 🔒 Security Notes

* Never upload your real `.env` file.
* Rotate API keys if exposed.
* Use `.gitignore` for secrets and virtual environments.

---

## 🚀 Future Improvements

* 🌐 Deploy online
* 💬 Chat history memory
* 📄 Support DOCX / TXT files
* 🎨 Better UI theme
* 👥 Multi-user login

---

## 👨‍💻 Author

**Akash Soni**
GitHub: [https://github.com/akash-soni7](https://github.com/akash-soni7)

---

## ⭐ Support

If you like this project, give it a **star** on GitHub ⭐