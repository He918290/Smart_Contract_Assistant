import io
import fitz  # PyMuPDF
from docx import Document
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter

def process_and_create_rag(file_input):
    try:
        # 1. Extract the file path from the Gradio component
        file_path = file_input.name
        full_text = ""

        # 2. Extract text directly from the path (Supports PDF and DOCX)
        if file_path.lower().endswith('.pdf'):
            with fitz.open(file_path) as doc:
                for page in doc:
                    full_text += page.get_text()
        
        elif file_path.lower().endswith(('.docx', '.doc')):
            doc = Document(file_path)
            full_text = "\n".join([para.text for para in doc.paragraphs])

        full_text = full_text.strip()
        
        # Log extraction results for debugging purposes
        print(f"--- Debug: Extracted {len(full_text)} characters ---")

        if len(full_text) < 10:
            # Fallback: Attempt to read as Binary if text extraction yields minimal content
            with open(file_path, "rb") as f:
                content = f.read()
                print(f"--- Debug Binary: File size is {len(content)} bytes ---")
            raise ValueError("The file is being blocked by the system or is empty. Try moving the project folder to C:/Directly (out of OneDrive).")

        # 3. Initialize RAG Pipeline (FAISS + Llama3)
        # Split the text into manageable chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        splits = text_splitter.create_documents([full_text])


        # Generate embeddings using local Llama3    
        embeddings = OllamaEmbeddings(model="llama3")
        vectorstore = FAISS.from_documents(splits, embeddings)

        # Setup the LLM and the retrieval chain
        llm = OllamaLLM(model="llama3", base_url="http://127.0.0.1:11434")
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer based on context: {context}"),
            ("human", "{input}"),
        ])
        
        combine_docs_chain = create_stuff_documents_chain(llm, prompt)
        return create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)
        # Catch and log detailed errors for troubleshooting
    except Exception as e:
                # Catch and log detailed errors for troubleshooting
        print(f"Detailed Error: {str(e)}")
        raise Exception(f"Read Error: {str(e)}")