# Chat-with-PDF-using-AWS-Bedrock
This project is a Streamlit application that lets you chat with your PDF documents using Amazon Bedrock models (Claude, Mistral) and Titan embeddings.
It combines LangChain, Bedrock, and FAISS vector search to enable retrieval-augmented generation (RAG).

## Features
1. Load and split PDFs into chunks
2. Embed documents using Titan Embed Text v2
3. Store & search embeddings locally with FAISS
4. Chat with your documents using:
   Anthropic Claude (via Bedrock)
   Mistral (via Bedrock)
5. Interactive Streamlit UI

## Architecture

Data ingestion: PDFs loaded & split into text chunks

Embeddings: Titan embeddings generated for chunks

Vector store: Embeddings stored in FAISS index

LLM Query: Claude or Mistral fetches relevant chunks & answers

Streamlit App: Simple UI to chat with documents

## AWS Setup

Make sure to have AWS credentials configured (with Bedrock access):
```
aws configure
```
Ensure the region is set correctly (e.g., eu-north-1).

## Models used in this project:

1. amazon.titan-embed-text-v2:0 (Embeddings)
2. eu.anthropic.claude-sonnet-4-20250514-v1:0 (Claude chat)
3. eu.mistral.pixtral-large-2502-v1:0 (Mistral chat)

## Running the App

Start Streamlit:
```
streamlit run app.py
```

Open in browser at http://localhost:8501

## Usage
1. Upload or place your PDFs in the data/ folder
2. In the sidebar, click Vectors Update to process PDFs
3. Enter a question in the text box
4. Choose Claude Output or Mistral Output
5. Get answers grounded in your PDF content

<img width="2266" height="956" alt="image" src="https://github.com/user-attachments/assets/d1aba9ac-4cb9-4e08-abe9-5eb4d31f016a" />


<img width="1272" height="982" alt="image" src="https://github.com/user-attachments/assets/2edd1c1b-b945-4fd2-9c5e-47d576166232" />

   
