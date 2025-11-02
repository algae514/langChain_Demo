import os
from typing import List, Any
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

# LangChain community imports for vector stores
from langchain_community.vectorstores import FAISS

# Text splitting for chunking documents
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def get_llm() -> ChatGoogleGenerativeAI:
    """
    Initialize and return a Google Gemini LLM instance.
    
    Returns:
        ChatGoogleGenerativeAI: Configured LLM instance
    """
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.7,
    )


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Initialize and return HuggingFace embeddings model (free, runs locally).
    
    Returns:
        HuggingFaceEmbeddings: Configured embeddings model
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )


def create_sample_documents() -> List[Document]:
    """
    Create sample documents for demonstration purposes.
    In a real application, these would be loaded from files or databases.
    
    Returns:
        List[Document]: List of Document objects containing sample content
    """
    sample_docs = [
        Document(
            page_content="""
            LangChain is a framework for developing applications powered by language models.
            It provides tools and abstractions for working with LLMs, including:
            - Prompt management and optimization
            - Chain composition for complex workflows
            - Memory management for conversational applications
            - Integration with various data sources and vector stores
            """,
            metadata={"source": "langchain_intro", "topic": "framework_overview"}
        ),
        Document(
            page_content="""
            Retrieval Augmented Generation (RAG) combines information retrieval with generation.
            RAG systems retrieve relevant documents from a knowledge base and use them as context
            when generating responses. This allows LLMs to access up-to-date information and
            reduces hallucination by grounding responses in retrieved facts.
            """,
            metadata={"source": "rag_explanation", "topic": "rag_concept"}
        ),
        Document(
            page_content="""
            Vector stores are specialized databases that store embeddings of documents.
            They enable semantic search by finding documents with similar meanings to a query.
            Common vector stores include FAISS, Chroma, Pinecone, and Weaviate.
            Vector stores are essential for RAG implementations as they allow efficient
            retrieval of relevant context from large document collections.
            """,
            metadata={"source": "vector_stores", "topic": "embeddings_and_storage"}
        ),
        Document(
            page_content="""
            LangChain Expression Language (LCEL) is a declarative way to compose chains.
            It uses the pipe operator (|) to connect components together. For example:
            chain = prompt | llm | output_parser
            LCEL makes it easy to build complex workflows while keeping code readable.
            """,
            metadata={"source": "lcel_guide", "topic": "langchain_features"}
        ),
        Document(
            page_content="""
            Embeddings are numerical representations of text that capture semantic meaning.
            Similar texts have similar embeddings, allowing us to find related content.
            Sentence transformer models convert text into vector representations that
            can be used for semantic search and similarity calculations.
            """,
            metadata={"source": "embeddings_explanation", "topic": "embeddings_and_storage"}
        ),
    ]
    return sample_docs


def load_and_split_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into smaller chunks for better retrieval.
    
    Args:
        documents: List of Document objects to split
        
    Returns:
        List[Document]: List of chunked Document objects
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # Maximum characters per chunk
        chunk_overlap=50,     # Overlap between chunks for context preservation
        length_function=len,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks


def create_vector_store(documents: List[Document]) -> FAISS:
    """
    Create a FAISS vector store from documents.
    
    Args:
        documents: List of Document objects to embed and store
        
    Returns:
        FAISS: Initialized vector store with embedded documents
    """
    embeddings = get_embeddings()
    
    # Create vector store from documents
    vector_store = FAISS.from_documents(documents, embeddings)
    print(f"Created vector store with {len(documents)} document embeddings")
    
    return vector_store


def create_retrieval_chain(vector_store: FAISS, llm: ChatGoogleGenerativeAI) -> Any:
    """
    Create a RAG chain that retrieves relevant documents and generates responses.
    
    Args:
        vector_store: FAISS vector store containing document embeddings
        llm: Language model for generating responses
        
    Returns:
        RAG chain ready to process queries
    """
    # Create a retriever from the vector store
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}  # Retrieve top 3 most similar documents
    )
    
    # Define the prompt template for RAG
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided context.

Use the following context to answer the user's question. If the context doesn't contain 
enough information to answer the question, say so. Be accurate and concise.

Context:
{context}"""),
        ("human", "{question}")
    ])
    
    # Define the RAG chain using LCEL (LangChain Expression Language)
    # Format: {question} -> retrieve docs -> format context -> prompt -> llm -> parse
    rag_chain = (
        {"context": retriever | format_documents, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


def format_documents(docs: List[Document]) -> str:
    """
    Format a list of documents into a single string for use in prompts.
    
    Args:
        docs: List of Document objects to format
        
    Returns:
        str: Formatted string containing all document contents
    """
    return "\n\n".join([f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}" 
                        for doc in docs])


def simple_rag_example() -> None:
    """
    Basic RAG example: Create vector store and answer a question.
    Demonstrates the core RAG workflow.
    """
    print("=" * 60)
    print("Simple RAG Example")
    print("=" * 60)
    
    # Step 1: Create sample documents
    print("\n1. Creating sample documents...")
    documents = create_sample_documents()
    
    # Step 2: Split documents into chunks
    print("\n2. Splitting documents into chunks...")
    chunks = load_and_split_documents(documents)
    
    # Step 3: Create vector store
    print("\n3. Creating vector store with embeddings...")
    vector_store = create_vector_store(chunks)
    
    # Step 4: Initialize LLM
    print("\n4. Initializing LLM...")
    llm = get_llm()
    
    # Step 5: Create RAG chain
    print("\n5. Creating RAG chain...")
    rag_chain = create_retrieval_chain(vector_store, llm)
    
    # Step 6: Ask a question
    print("\n6. Querying RAG system...")
    question = "What is RAG and how does it work?"
    print(f"\nQuestion: {question}")
    
    answer = rag_chain.invoke(question)
    print(f"\nAnswer: {answer}\n")


def main() -> None:
    """
    Main function to run the simple RAG example.
    For additional examples and variations, see rag_reference.py
    """
    simple_rag_example()


if __name__ == "__main__":
    main()

