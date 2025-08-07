# 📄 DRDO PM Answering System (RAG using Gemini & LangChain)

A GenAI-powered Question-Answering application that allows users to query the **DRDO Procurement Manual (PM-2020)** and receive contextual, beginner-friendly answers. The system integrates **LangChain**, **Google Gemini Pro**, **Hugging Face Embeddings**, and **ChromaDB** to implement a powerful **Retrieval-Augmented Generation (RAG)** pipeline — all through a simple **Streamlit web interface**.

---

## 🔍 Features

- ✅ Extracts content from large PDFs using `PyPDFLoader`
- ✅ Embeds and indexes text chunks using Sentence Transformers + ChromaDB
- ✅ Retrieves relevant context dynamically using semantic similarity
- ✅ Uses **Google Gemini Pro** to generate human-like, context-rich answers
- ✅ Clean, interactive front-end with **Streamlit**
- ✅ Ideal for non-technical users to understand complex documents

---

## 🧠 How It Works

1. **Document Loading & Chunking**: Loads `PM-2020.pdf` and splits it into large overlapping chunks for context preservation.
2. **Embedding**: Each chunk is embedded using `all-MiniLM-L6-v2` and stored in a Chroma vector store.
3. **Query Input**: User submits a question in the Streamlit interface.
4. **Context Retrieval**: Top 6 relevant chunks are retrieved from Chroma using cosine similarity.
5. **Prompt Creation**: A custom prompt is generated combining the query and retrieved context.
6. **Answer Generation**: The prompt is passed to Google Gemini Pro, which returns a friendly, complete answer.
7. **Display**: The final answer is displayed to the user in the Streamlit app.

---

## 🚀 Tech Stack

- **Frontend/UI**: Streamlit  
- **Language Model**: Google Gemini Pro  
- **Document Processing**: LangChain, PyPDFLoader  
- **Embeddings**: Hugging Face (MiniLM)  
- **Vector Store**: ChromaDB  
- **Prompt Engineering**: Custom RAG-style prompt  

---

## 🛠️ Installation

### 🔧 Prerequisites

- Python 3.8+
- A valid [Google Gemini API Key](https://makersuite.google.com/app)

### 📦 Install Dependencies

```bash
pip install langchain chromadb pypdf sentence-transformers \
            google-generativeai langchain-community streamlit
