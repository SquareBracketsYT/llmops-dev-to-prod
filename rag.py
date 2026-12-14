import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables from .env file
load_dotenv()

DATA_PATH = Path("data/policies")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def create_vector_store():
    documents = []
    # 1. Load policy documents
    for file_path in DATA_PATH.glob("*.txt"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        documents.extend(loader.load())

    # 2. Split documents into smaller chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
        )
    chunks = splitter.split_documents(documents)

    # 3. Create embeddings for the chunks
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 4. Create a FAISS vector store from the embeddings
    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store
    

def retrieve_documents(query, vector_store, top_k=5):
    # Retrieve the top k relevant documents based on the query
    relevant_docs = vector_store.similarity_search(query, k=top_k)
    return relevant_docs


# Testing code (uncomment to run)
# question = "What is the return policy for online purchases?"
# # Create the vector store
# vector_store = create_vector_store()
# # Retrieve relevant documents based on the question
# relevant_documents = retrieve_documents(question, vector_store)
# for result in relevant_documents:
#     print("Source Document:", result.metadata.get("source", "Unknown"))
#     print("Content:", result.page_content)


def get_context(vector_store, query, top_k=5):
    # Retrieve relevant documents based on the query
    relevant_docs = retrieve_documents(query, vector_store, top_k)
    context_parts = []
    sources = []
    for doc in relevant_docs:
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        context_parts.append(doc.page_content)
        sources.append(source)

    context = "\n\n".join(context_parts)
    return context, list(set(sources))  # Return unique sources