# Imports and Setup
import os
import signal
import sys
import streamlit as st
import google.generativeai as genai

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

# API Key Configuration
GEMINI_API_KEY = "-"
genai.configure(api_key=GEMINI_API_KEY)

# Load and process the PDF once (outside Streamlit)
@st.cache_resource
def load_and_embed_docs():
    loader = [PyPDFLoader("PM-2020.pdf")]
    docs = []
    for file in loader:
        docs.extend(file.load())

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000000, chunk_overlap=5000)
    pages = text_splitter.split_documents(docs)

    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': 'cpu'})
    vectorstore = Chroma.from_documents(pages, embedding_function, persist_directory="./chroma_db_nccn")
    return vectorstore

vectorstore = load_and_embed_docs()

# Signal handler for CLI exits (optional)
def signal_handler(sig, frame):
    print('\nThanks for using Gemini!')
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# Get context from vector DB
def get_relevant_context_from_db(query):
    context = ""
    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = Chroma(persist_directory="./chroma_db_nccn", embedding_function=embedding_function)
    search_results = vector_db.similarity_search(query, k=6)
    for result in search_results:
        context += result.page_content + "\n"
    return context

# Prompt Builder
def generate_rag_prompt(query, context):
    escaped = context.replace("'", "").replace('"', "").replace("\n", " ")
    prompt = f"""
    You are a helpful and informative bot that answers questions using the reference context provided below.
    Make sure your answer is complete, clear, and beginner-friendly.
    Avoid technical jargon. If the context is irrelevant, you may ignore it.

    QUESTION: {query}
    CONTEXT: {escaped}

    ANSWER:
    """
    return prompt

# Gemini Content Generation
def generate_answer(prompt):
    model = genai.GenerativeModel(model_name='gemini-pro')
    response = model.generate_content(prompt)
    return response.text

# --- STREAMLIT UI ---
st.title("DRDO PM Answering System (RAG using Gemini)")

query = st.text_area("Enter your question about the DRDO Procurement Manual:")
if st.button("Generate Answer"):
    if query.strip():
        with st.spinner("Retrieving context and generating answer..."):
            context = get_relevant_context_from_db(query)
            prompt = generate_rag_prompt(query, context)
            answer = generate_answer(prompt)
        st.subheader("Answer:")
        st.write(answer)
    else:
        st.warning("Please enter a valid question.")
