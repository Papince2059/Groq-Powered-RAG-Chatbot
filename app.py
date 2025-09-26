import streamlit as st
from PyPDF2 import PdfReader
import os
from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup

# --- LangChain Imports ---
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains.combine_documents.stuff import create_stuff_documents_chain

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
FAISS_INDEX_PATH = "faiss_index"
EMBEDDING_MODEL_NAME = "hkunlp/instructor-large"

# ----------------- Helper Functions -----------------
def get_pdf_text(pdf_docs):
    """Extracts text from a list of uploaded PDF files."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text

def fetch_url_text(url):
    """Fetches and extracts text content from a given URL."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        main_content = soup.find('main') or soup.find('article') or soup.body
        text = main_content.get_text(separator=' ', strip=True)
        return text
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching URL: {e}")
        return None

def get_text_chunks(text):
    """Splits a long text into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_text(text)

def get_embeddings():
    """Initializes and returns the Hugging Face embeddings model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

# ----------------- Core Logic -----------------
def create_and_save_vector_store(text_chunks):
    """Creates a FAISS vector store and saves it locally."""
    if not text_chunks:
        st.warning("No text to process. Please check the source.")
        return False
    try:
        with st.spinner("Creating vector store with Hugging Face Embeddings... This may take a moment."):
            embeddings = get_embeddings()
            vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
            vector_store.save_local(FAISS_INDEX_PATH)
        st.success("Document processed successfully! Ready for questions.")
        return True
    except Exception as e:
        st.error(f"Failed to create vector store. Error: {e}")
        return False

def handle_user_query(question, groq_api_key):
    """Handles a user's question by querying the vector store."""
    try:
        with st.spinner("Searching for answers with Groq... ⚡️"):
            embeddings = get_embeddings()
            
            if not os.path.exists(FAISS_INDEX_PATH):
                st.warning("No document has been processed yet. Please process a document first.")
                return

            vector_store = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
            
            # Limit the number of retrieved documents to prevent context length errors
            retriever = vector_store.as_retriever(search_kwargs={"k": 4})
            
            docs = retriever.invoke(question)

            prompt_template = """
            Answer the question as detailed as possible from the provided context.
            If the answer is not in the context, just say, "The answer is not available in the provided document."
            Do not provide a wrong answer.

            Context:\n{context}\n
            Question:\n{question}\n
            Answer:
            """
            
            model = ChatGroq(
                model_name="llama-3.1-8b-instant",
                temperature=0.3,
                groq_api_key=groq_api_key
            )
            
            prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
            chain = create_stuff_documents_chain(llm=model, prompt=prompt)
            
            response = chain.invoke({"context": docs, "question": question})
            
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.chat_message("assistant").write(response)

    except Exception as e:
        st.error(f"An error occurred while answering the question: {e}")

# ----------------- Main App UI -----------------
def main():
    st.set_page_config(page_title="Chat with Docs (Groq + HF)", page_icon="⚡️")
    st.header("Chat with PDF or URL (Groq + Hugging Face) ⚡️")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "source_name" not in st.session_state:
        st.session_state.source_name = "N/A"
    if "vector_store_created" not in st.session_state:
        st.session_state.vector_store_created = False
    
    with st.sidebar:
        st.title("About")
        st.markdown(
            "This app uses a **Hugging Face** model for document embeddings and the blazing fast **Groq LPU** for chat responses."
        )

        groq_api_key = os.getenv("GROQ_API_KEY")
        
        if not groq_api_key:
            st.error("Groq API Key not found!")
            st.info("Please add `GROQ_API_KEY` to your `.env` file for the chat model.")
            st.stop()
        
        st.markdown("---")
        st.subheader("1. Choose your source")
        input_source = st.radio("Input Source:", ("Upload PDF(s)", "Enter URL"), label_visibility="collapsed")
        
        if input_source == "Upload PDF(s)":
            pdf_docs = st.file_uploader("Upload your PDF Files", accept_multiple_files=True)
            if st.button("Process PDFs"):
                if pdf_docs:
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_text_chunks(raw_text)
                    if create_and_save_vector_store(text_chunks):
                        st.session_state.source_name = ", ".join([pdf.name for pdf in pdf_docs])
                        st.session_state.vector_store_created = True
                else:
                    st.warning("Please upload at least one PDF file.")
        else:
            url = st.text_input("Enter a URL to an article")
            if st.button("Process URL"):
                if url:
                    raw_text = fetch_url_text(url)
                    if raw_text:
                        text_chunks = get_text_chunks(raw_text)
                        if create_and_save_vector_store(text_chunks):
                            st.session_state.source_name = url
                            st.session_state.vector_store_created = True
                else:
                    st.warning("Please enter a URL.")
        
        st.markdown("---")
        st.info(f"**Current Source:** `{st.session_state.source_name}`")

    st.subheader("2. Ask Questions")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input("Ask a question about your document..."):
        if st.session_state.vector_store_created:
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)
            handle_user_query(prompt, groq_api_key)
        else:
            st.warning("Please process a document or URL from the sidebar first.")

if __name__ == "__main__":
    main()