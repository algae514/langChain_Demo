"""
RAG Implementation Reference Examples

This file contains additional RAG examples and variations for reference.
Use rag_implementation.py for the main simple example.
"""

import os
from typing import List
from dotenv import load_dotenv

# LangChain core imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# LangChain Google GenAI imports
from langchain_google_genai import ChatGoogleGenerativeAI

# LangChain HuggingFace imports for free local embeddings (LangChain 1.0 recommended)
from langchain_huggingface import HuggingFaceEmbeddings

# LangChain community imports for document loading and vector stores
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS

# Text splitting for chunking documents
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import shared functions from main implementation
from rag_implementation import (
    get_llm,
    get_embeddings,
    check_api_key,
    create_sample_documents,
    load_and_split_documents,
    create_vector_store,
    create_retrieval_chain,
    format_documents,
)

load_dotenv()


def multiple_questions_example() -> None:
    """
    Example showing how to ask multiple questions to the RAG system.
    """
    print("=" * 60)
    print("Multiple Questions RAG Example")
    print("=" * 60)
    
    check_api_key()
    
    # Setup (same as simple example)
    documents = create_sample_documents()
    chunks = load_and_split_documents(documents)
    vector_store = create_vector_store(chunks)
    llm = get_llm()
    
    # Create RAG chain (imported helper would work, but showing inline for reference)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided context.
        
Use the following context to answer the user's question. If the context doesn't contain 
enough information to answer the question, say so. Be accurate and concise.

Context:
{context}"""),
        ("human", "{question}")
    ])
    
    rag_chain = (
        {"context": retriever | format_documents, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )
    
    # Ask multiple questions
    questions = [
        "What is LangChain?",
        "What are vector stores used for?",
        "How does LCEL work?",
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{i}. Question: {question}")
        answer = rag_chain.invoke(question)
        print(f"   Answer: {answer}\n")


def rag_with_custom_retrieval_example() -> None:
    """
    Example showing custom retrieval settings (e.g., retrieving more/fewer documents).
    """
    print("=" * 60)
    print("Custom Retrieval RAG Example")
    print("=" * 60)
    
    check_api_key()
    
    documents = create_sample_documents()
    chunks = load_and_split_documents(documents)
    vector_store = create_vector_store(chunks)
    llm = get_llm()
    
    # Custom retriever with more documents
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}  # Retrieve top 5 documents instead of 3
    )
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant. Use the provided context to answer questions.
        
Context from knowledge base:
{context}"""),
        ("human", "{question}")
    ])
    
    rag_chain = (
        {"context": retriever | format_documents, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )
    
    question = "Tell me everything about embeddings and vector stores."
    print(f"\nQuestion: {question}")
    
    answer = rag_chain.invoke(question)
    print(f"\nAnswer: {answer}\n")


def load_documents_from_file(file_path: str) -> List[Document]:
    """
    Load documents from a text file.
    
    Args:
        file_path: Path to the text file to load
        
    Returns:
        List[Document]: List of Document objects loaded from file
        
    Raises:
        FileNotFoundError: If the file doesn't exist
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    loader = TextLoader(file_path)
    documents = loader.load()
    return documents


def rag_from_file_example(file_path: str = "sample_data.txt") -> None:
    """
    Example showing how to build RAG from documents in a file.
    This is more realistic for actual applications.
    
    Args:
        file_path: Path to the text file containing documents
    """
    print("=" * 60)
    print("RAG from File Example")
    print("=" * 60)
    
    check_api_key()
    
    # Try to load from file, fall back to sample documents if file doesn't exist
    try:
        print(f"\n1. Loading documents from {file_path}...")
        documents = load_documents_from_file(file_path)
    except FileNotFoundError:
        print(f"\n   File {file_path} not found. Using sample documents instead...")
        documents = create_sample_documents()
    
    # Rest of the RAG pipeline
    chunks = load_and_split_documents(documents)
    vector_store = create_vector_store(chunks)
    llm = get_llm()
    rag_chain = create_retrieval_chain(vector_store, llm)
    
    question = "What is the main topic of these documents?"
    print(f"\nQuestion: {question}")
    
    answer = rag_chain.invoke(question)
    print(f"\nAnswer: {answer}\n")


def main() -> None:
    """
    Main function to run reference RAG examples.
    Uncomment the examples you want to run.
    """
    # Multiple questions example
    # multiple_questions_example()
    
    # Custom retrieval example
    # rag_with_custom_retrieval_example()
    
    # RAG from file example (requires sample_data.txt file)
    # rag_from_file_example("sample_data.txt")
    
    print("This file contains reference examples.")
    print("Run individual examples by uncommenting them in main() or calling them directly.")


if __name__ == "__main__":
    main()

