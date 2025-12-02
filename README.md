# Document Q&A Chatbot using Amazon Bedrock 💁

A Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content using Amazon Bedrock's foundation models.

## Features

- 📄 PDF document upload and processing
- 🔍 Semantic search using FAISS vector store
- 🤖 AI-powered question answering with Amazon Bedrock
- 💬 Interactive chat interface built with Streamlit
- 🔐 Secure credential management with `.env` file

## Architecture

- **Document Processing**: PyPDF for PDF loading, LangChain for text splitting
- **Embeddings**: Amazon Titan Embeddings V2
- **Vector Store**: FAISS for efficient similarity search
- **LLM**: Configurable (Claude 3, Llama 3, or Titan Text)
- **Frontend**: Streamlit web interface

## Prerequisites

- Python 3.8+
- AWS Account with Bedrock access
- AWS credentials configured

## Installation

1. **Clone the repository**
   ```bash
   cd Document-QA-using-Amazon-Bedrock
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure AWS credentials**
   
   Edit the `.env` file and add your AWS credentials:
   ```env
   AWS_ACCESS_KEY_ID=your_access_key_here
   AWS_SECRET_ACCESS_KEY=your_secret_key_here
   AWS_DEFAULT_REGION=us-east-1
   ```

## AWS Bedrock Setup

1. **Enable Model Access**
   - Go to AWS Console → Bedrock → Model access
   - Request access to:
     - Amazon Titan Embeddings V2
     - Amazon Titan Text Express (or your preferred LLM)
     - Meta Llama 3 70B (optional)

2. **Get AWS Credentials**
   - AWS Console → Security Credentials → Access keys
   - Create new access key for CLI
   - Save the Access Key ID and Secret Access Key

## Usage

1. **Run the application**
   ```bash
   streamlit run main.py
   ```

2. **Upload a document**
   - Click "Browse files" in the sidebar
   - Select a PDF file
   - Click "Process Document" to create embeddings

3. **Ask questions**
   - Type your question in the chat input
   - The AI will answer based on the document content

## Project Structure

```
Document-QA-using-Amazon-Bedrock/
├── main.py                 # Streamlit frontend
├── rag_backend.py          # RAG logic and Bedrock integration
├── requirements.txt        # Python dependencies
├── .env                    # AWS credentials (not in git)
├── .gitignore             # Git ignore rules
└── README.md              # This file
```

## Configuration

### Changing the LLM Model

Edit `rag_backend.py` in the `get_llm()` function:

**For Llama 3 70B:**
```python
llm = ChatBedrock(
    model_id="meta.llama3-70b-instruct-v1:0",
    model_kwargs={
        "max_gen_len": 512,
        "temperature": 0.5,
        "top_p": 0.9
    }
)
```

**For Claude 3 Haiku:**
```python
llm = ChatBedrock(
    model_id="anthropic.claude-3-haiku-20240307-v1:0",
    model_kwargs={
        "max_tokens": 512,
        "temperature": 0.5,
        "top_p": 0.9
    }
)
```

## Troubleshooting

### ResourceNotFoundException
- **Issue**: Model access not granted
- **Solution**: Enable model access in AWS Bedrock Console

### ValidationException
- **Issue**: Wrong model parameters
- **Solution**: Check `model_kwargs` match the model type

### Import Errors
- **Issue**: Missing dependencies
- **Solution**: Run `pip install -r requirements.txt`

## Cost Considerations

- **Embeddings**: ~$0.0001 per 1K tokens (Titan V2)
- **LLM**: Varies by model
  - Titan Text Express: ~$0.0002 per 1K tokens
  - Llama 3 70B: ~$0.00099 per 1K tokens
  - Claude 3 Haiku: ~$0.00025 per 1K tokens

## Security Notes

⚠️ **Never commit your `.env` file to version control!**

The `.gitignore` file is configured to exclude:
- `.env` (AWS credentials)
- `faiss_index/` (vector store)
- `*.pdf` (uploaded documents)

## License

This project is for educational purposes as part of the AI-For-Bharat workshop.

## Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Powered by [Amazon Bedrock](https://aws.amazon.com/bedrock/)
- UI with [Streamlit](https://streamlit.io/)
