# RAG Document Q&A 🤖

An AI-powered document question-answering system that allows users to ask questions about a PDF and receive answers using Retrieval-Augmented Generation (RAG).

## Project Overview

This project uses RAG technology to retrieve relevant information from a PDF document and generate accurate answers using Google's Gemini API.

## Technologies Used

- Python
- LangChain
- Google Gemini API
- Sentence Transformers
- ChromaDB
- Streamlit
- PyPDF

## Features

- Upload and process PDF content (currently configured for a study guide).
- Split documents into smaller text chunks.
- Generate text embeddings.
- Store embeddings in ChromaDB.
- Retrieve relevant information based on user questions.
- Generate answers using Gemini.
- Display PDF source page numbers.
- Chat-style user interface.
- Clear chat history.

## Project Workflow

PDF Document → Text Extraction → Text Chunking → Embeddings → ChromaDB → Retrieval → Gemini API → Answer

## How to Run

1. Clone or download the project.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Create a `.env` file and add your Gemini API key:

   GEMINI_API_KEY=your_api_key_here

5. Run the application:

   streamlit run streamlit_app.py

## Project Goal

To understand and implement Retrieval-Augmented Generation and build a practical AI-powered document assistant.