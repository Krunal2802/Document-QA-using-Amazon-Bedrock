import streamlit as st
import rag_backend
import os
from dotenv import load_dotenv

load_dotenv() # Load environment variables from .env file

st.set_page_config(page_title="Document Q&A with Bedrock", layout="wide")

st.title("Document Q&A Chatbot using Amazon Bedrock 💁")

# Sidebar for file upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file is not None:
        # Save the uploaded file locally
        file_path = os.path.join("temp_doc.pdf")
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("File uploaded successfully!")
        
        if st.button("Process Document"):
            with st.spinner("Processing..."):
                try:
                    docs = rag_backend.data_ingestion(file_path)
                    rag_backend.get_vector_store(docs)
                    st.success("Vector Store Created Successfully!")
                except Exception as e:
                    st.error(f"Error processing document: {e}")

# Main chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your document"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Load the vector store
                # Note: In a real app, you might want to load this once or cache it
                # For simplicity, we reload or assume it exists
                if os.path.exists("faiss_index"):
                    vectorstore = rag_backend.load_vector_store()
                    
                    llm = rag_backend.get_llm()
                    response = rag_backend.get_response_llm(llm, vectorstore, prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                else:
                    st.error("Please upload and process a document first.")
            except Exception as e:
                st.error(f"Error generating response: {e}")
                import traceback
                st.code(traceback.format_exc())
