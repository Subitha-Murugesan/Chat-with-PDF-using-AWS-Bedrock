import json
import os
import sys
import boto3
import streamlit as st

## using Titan embed text model to generate text embedding
# langchain provides easy integration with bedrock models

from langchain.embeddings import BedrockEmbeddings
from langchain.llms.bedrock import Bedrock
from langchain_aws import ChatBedrock


# embedding part

#data ingestion
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFDirectoryLoader

#vector embeddings and vector db
from langchain.vectorstores import FAISS

##LLM models
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

#bedrock client
bedrock=boto3.client("bedrock-runtime", region_name="eu-north-1")
embeddings=BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0", client=bedrock)

#data ingestion
def data_ingestion():
    loader=PyPDFDirectoryLoader("data")
    documents=loader.load()

    text_splitter=RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)

    docs=text_splitter.split_documents(documents)
    return docs

##vector embeddings and vector db
def get_vector_store(docs):
    vectorstore=FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("faiss_index")



def get_claude_llm():
    #create a anthropic bedrock model
    llm=ChatBedrock(model_id="eu.anthropic.claude-sonnet-4-20250514-v1:0", client=bedrock) # inference modelid
    return llm

def get_mistral_llm():
    #create a anthropic bedrock model
    llm=ChatBedrock(model_id="eu.mistral.pixtral-large-2502-v1:0", client=bedrock) # inference modelid
    return llm


prompt_template = """

Human: Use the following pieces of context to provide a 
concise answer to the question at the end but usse atleast summarize with 
250 words with detailed explaantions. If you don't know the answer, 
just say that you don't know, don't try to make up an answer.
<context>
{context}
</context

Question: {question}

Assistant:"""

PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

def get_response_llm(llm,vectorstore_faiss,query):
    #create a retrieval based qa chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore_faiss.as_retriever(search_type="similarity", search_kwargs={"k":3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    answer = qa({"query":query})
    return answer["result"]



def main():
    st.set_page_config("Chat PDF")
    
    st.header("Chat with PDF using AWS Bedrock💁")

    user_question = st.text_input("Ask a Question from the PDF Files")

    with st.sidebar:
        st.title("Update Or Create Vector Store:")
        
        if st.button("Vectors Update"):
            with st.spinner("Processing..."):
                docs = data_ingestion()
                get_vector_store(docs)
                st.success("Done")

    if st.button("Claude Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )
            llm=get_claude_llm()
            
            #faiss_index = get_vector_store(docs)
            st.write(get_response_llm(llm,faiss_index,user_question))
            st.success("Done")

    if st.button("Mistral Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )
            llm=get_mistral_llm()
            
            #faiss_index = get_vector_store(docs)
            st.write(get_response_llm(llm,faiss_index,user_question))
            st.success("Done")

if __name__ == "__main__":
    main()





