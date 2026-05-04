# 📑Smart Document Assistant: Local RAG with Llama 3

An advanced Retrieval-Augmented Generation (RAG) application designed for academic labs and professional documents. This system allows users to interact with their PDF and DOCX files locally, ensuring 100% data privacy and high-speed processing without the need for external API keys.

##  📋Setup
1. Install requirements: `pip install -r requirements.txt`
2. Ensure Ollama is running with: `ollama run llama3`
3. Run the app: `python app.py`

## 🚀key Features
- Full Privacy: All data remains local; no cloud processing or external data leaks.

- Multi-Format Support: Advanced parsing for both .pdf and .docx files using specialized loaders.

- Optimized Retrieval: Uses FAISS (Facebook AI Similarity Search) for industry-standard, high-speed vector indexing.

- Modular Architecture: Clean separation between the UI (Gradio), the Ingestion logic, and the RAG Pipeline.

- Modern Tech Stack: Built with the latest versions of LangChain, Ollama, and FAISS.

## 🛠️Technical Architecture
- ngestion: Documents are loaded and extracted via PyMuPDF and python-docx to ensure text integrity.

- Splitting: Documents are split into manageable chunks using RecursiveCharacterTextSplitter to maintain context.

- Embedding: Text chunks are converted into numerical vectors using the llama3 model.

- Vector Store: High-dimensional vectors are stored and queried using a local FAISS index.

- Retrieval & Generation: User queries fetch relevant chunks, which are then passed to the LLM (Llama 3) for a grounded response.


## 📂Project Structure
- app.py : Handles the Gradio UI and user interaction logic.
- rag_pipeline.py : Orchestrates the FAISS vector store creation and LangChain retrieval chain.
- ingestion.py :(Optional/Modular) Contains helper logic for specialized document loading
- requirements.txt : Comprehensive list of all Python package dependencies. 