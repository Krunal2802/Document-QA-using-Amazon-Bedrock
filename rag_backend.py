import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_aws import ChatBedrock 
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

# 1. Data Ingestion
def data_ingestion(file_path):
    """
    Load and split PDF documents into chunks.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        List of document chunks
    """
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    # Split the documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    docs = text_splitter.split_documents(documents)
    return docs

# 2. Vector Store and Embeddings
def get_vector_store(docs):
    """
    Create FAISS vector store from documents using Bedrock embeddings.
    
    Args:
        docs: List of document chunks
        
    Returns:
        FAISS vectorstore instance
    """
    # Initialize Bedrock Embeddings
    # Using Titan Embeddings V2 (recommended for better performance)
    bedrock_embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",  # Updated to v2
        region_name=os.environ.get("AWS_REGION", "us-east-1")
    )
    
    # Create Vector Store
    vectorstore = FAISS.from_documents(docs, bedrock_embeddings)
    vectorstore.save_local("faiss_index")
    return vectorstore

# 3. Load existing vector store
def load_vector_store():
    """
    Load existing FAISS vector store from disk.
    
    Returns:
        FAISS vectorstore instance
    """
    bedrock_embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        region_name=os.environ.get("AWS_REGION", "us-east-1")
    )
    vectorstore = FAISS.load_local(
        "faiss_index", 
        bedrock_embeddings,
        allow_dangerous_deserialization=True  # Required for FAISS
    )
    return vectorstore

# 4. LLM Setup
def get_llm():
    """
    Returns:
        ChatBedrock instance configured for Titan
    """
    llm = ChatBedrock(
        model_id="anthropic.claude-3-haiku-20240307-v1:0",
        model_kwargs={
            "maxTokenCount": 512,
            "temperature": 0.5,
            "topP": 0.9
        },
        region_name=os.environ.get("AWS_REGION", "us-east-1")
    )
    return llm

# 5. Retrieval and Generation
def get_response_llm(llm, vectorstore, query):
    """
    Generate response using RAG (Retrieval Augmented Generation).
    
    Args:
        llm: Language model instance
        vectorstore: FAISS vectorstore
        query: User query string
        
    Returns:
        Generated answer string
    """
    # Updated prompt template
    prompt = ChatPromptTemplate.from_template("""
Answer the following question based only on the provided context. 
If you cannot answer the question based on the context, say "I don't have enough information to answer this question."

<context>
{context}
</context>

Question: {input}

Answer:""")
    
    # Create document chain
    document_chain = create_stuff_documents_chain(llm, prompt)
    
    # Create retriever with configurable parameters
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
    )
    
    # Create retrieval chain
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    # Get response
    response = retrieval_chain.invoke({"input": query})
    
    return response["answer"]

# 6. Advanced: Get response with sources
def get_response_with_sources(llm, vectorstore, query):
    """
    Generate response with source documents.
    
    Args:
        llm: Language model instance
        vectorstore: FAISS vectorstore
        query: User query string
        
    Returns:
        Dictionary with answer and source documents
    """
    prompt = ChatPromptTemplate.from_template("""
Answer the following question based only on the provided context. 
If you cannot answer the question based on the context, say "I don't have enough information to answer this question."

<context>
{context}
</context>

Question: {input}

Answer:""")
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    response = retrieval_chain.invoke({"input": query})
    
    return {
        "answer": response["answer"],
        "source_documents": response.get("context", [])
    }

# 7. Initialize complete RAG system
def initialize_rag_system(pdf_path):
    """
    Complete initialization of RAG system from PDF.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        Tuple of (llm, vectorstore)
    """
    # Ingest and process documents
    docs = data_ingestion(pdf_path)
    print(f"Loaded {len(docs)} document chunks")
    
    # Create vector store
    vectorstore = get_vector_store(docs)
    print("Vector store created and saved")
    
    # Initialize LLM
    llm = get_llm()
    print("LLM initialized")
    
    return llm, vectorstore

# 8. Query existing system
def query_existing_system(query):
    """
    Query an already initialized RAG system.
    
    Args:
        query: User query string
        
    Returns:
        Answer string
    """
    vectorstore = load_vector_store()
    llm = get_llm()
    response = get_response_llm(llm, vectorstore, query)
    return response