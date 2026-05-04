import gradio as gr
from rag_pipeline import process_and_create_rag as build_rag_system

# Global variable to store the RAG Chain instance
rag_chain = None

def process_file(file):
    global rag_chain
    try:
        if file is None:
            return "❌ Please upload a file first!"
        
        # Send the file path to the pipeline module
        # The pipeline handles: Loading -> Splitting -> Embedding -> VectorStore
        rag_chain = build_rag_system(file)
        
        return "✅ System Initialized! You can now start the chat."
    except Exception as e:
        # Log the error to the terminal for debugging
        print(f"Error in app.py: {str(e)}")
        return f"❌ Error: {str(e)}"

def chat_func(message, history):
    global rag_chain
    if rag_chain is None:
        return "Please upload a document and click 'Initialize' first."
    
    try:
        # Invoke the chain to get a response
        # Using the standard 'input' key for LangChain chains
        response = rag_chain.invoke({"input": message})
        return response["answer"]
    except Exception as e:
        return f"Error during chat: {str(e)}"

# Build the Gradio Interface
with gr.Blocks(title="Smart Assistant") as demo:
    gr.Markdown("# 📑 Smart Document Assistant (Ollama + LangChain)")
    
    with gr.Row():
        with gr.Column(scale=1):
            # Use 'filepath' to ensure the file path is passed correctly to the backend
            file_input = gr.File(label="Upload Lab (PDF/DOCX)", file_count="single")
            btn = gr.Button("Initialize Assistant")
            status = gr.Textbox(label="System Status", interactive=False)
            
        with gr.Column(scale=2):
            # Standard ChatInterface for user interaction
            gr.ChatInterface(fn=chat_func)

    # Trigger file processing on button click
    btn.click(process_file, inputs=[file_input], outputs=[status])

if __name__ == "__main__":
    # Launch the app with debugging enabled
    demo.launch(share=False, debug=True)