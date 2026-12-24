# ⚖️ Tenant RAG Advisor

An AI-powered legal chatbot based on India's Model Tenancy Act, 2021.

## Features
- Ask questions about tenancy laws.
- Retrieve relevant legal information using semantic search.
- Generate context-aware answers using Google Gemini AI.
- Search documents using Qdrant vector database.
- Interactive chatbot built with Streamlit.

## Technologies Used
- Python
- Retrieval-Augmented Generation (RAG)
- BGE Embeddings
- Qdrant
- Google Gemini API
- Streamlit

## Project Structure
- `app.py` – Streamlit chatbot interface.
- `rag.py` – Retrieval and answer generation.
- `build.py` – Document processing and vector database creation.

## Run Locally

```cmd
uv sync
uv run streamlit run app.py
```

## Disclaimer
This project provides educational information and is not a substitute for professional legal advice.