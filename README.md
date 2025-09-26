# Project Workflow: RAG Chatbot with Streamlit

1. **Set Up Environment**
   - Create a virtual environment:
     ```
     python -m venv myenv
     ```
   - Activate the environment:
     - On Windows (PowerShell):
       ```
       myenv\Scripts\Activate
       ```
     - On Windows (cmd):
       ```
       myenv\Scripts\activate.bat
       ```
     - On Linux/Mac:
       ```
       source myenv/bin/activate
       ```

2. **Install Dependencies**
   - Install required packages:
     ```
     pip install -r requirements.txt
     ```

3. **Configure API Keys**
   - Create a `.env` file in the project root with your API keys:
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     GOOGLE_API_KEY=your_google_api_key_here
     ```

4. **Run the Application**
   - Start the Streamlit app:
     ```
     streamlit run app.py
     ```

5. **Using the App**
   - Select the AI model (Google AI or ChatGPT) in the sidebar.
   - Upload one or more PDF files.
   - Click "Submit & Process" to process the PDFs.
   - Ask questions about the uploaded PDFs in the input box.
   - View the chat history in the main area (most recent at the top).
   - Download the full conversation as a CSV from the sidebar.
   - Use the "Reset" button to clear the chat and upload new PDFs.

---

## Architecture Diagram (Text)

```
+-------------------+         +-------------------+         +---------------------+
|                   |         |                   |         |                     |
|   User Interface  +-------->+   Streamlit App   +-------->+    AI Model/API     |
|  (Web Browser)    |         |    (app.py)       |         | (Google AI/ChatGPT) |
|                   |         |                   |         |                     |
+-------------------+         +-------------------+         +---------------------+
        |                            |                              |
        |   Upload PDFs, Ask Qs      |                              |
        |--------------------------->|                              |
        |                            |                              |
        |   View Answers, Download   |                              |
        |<---------------------------|                              |
        |                            |                              |
        |                            |   Extract Text, Chunk,       |
        |                            |   Embed, Store in Vector DB  |
        |                            |----------------------------->|
        |                            |                              |
        |                            |   Query, Get Answer          |
        |                            |<-----------------------------|
```

**Legend:**
- User interacts with the Streamlit web app.
- Streamlit handles PDF upload, text extraction, chunking, embedding, and vector storage.
- User asks questions; Streamlit retrieves relevant chunks and sends them to the selected AI model (Google AI or ChatGPT) for answers.
- Answers and chat history are displayed and can be downloaded.

---

**Note:**
- Only Google AI and ChatGPT are supported.
- Make sure your API keys are valid and you have quota for the selected model.
- If you switch models, the app will use the corresponding API key from `.env`.





github link :  https://github.com/Papince2059/RAG_chatbot