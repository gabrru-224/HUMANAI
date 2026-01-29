# 🤖 Website-Based Chatbot (RAG)

A Streamlit application that allows users to chat with any website content using Retrieval-Augmented Generation (RAG).

## 🚀 Features
- **URL Crawling:** Extracts clean text from websites, automatically filtering out headers, footers, and navigation.
- **Strict Grounding:** Answers are generated *only* from the provided content. If the answer isn't there, it explicitly states so.
- **Session Memory:** Maintains context during the conversation.
- **Local Embeddings:** Uses HuggingFace for cost-effective, local vector processing.

## 🛠️ Architecture & Justification

### 1. LLM: Google Gemini (3-flash-preview)
- **Why?** Gemini 3 Flash is highly efficient, has a large context window, and is currently one of the most cost-effective models for RAG tasks. It outperforms older open-source models in reasoning while being faster than GPT-4.

### 2. Vector Database: FAISS (Facebook AI Similarity Search)
- **Why?** FAISS is lightweight and runs entirely locally in memory. For a short-term session-based chatbot, using a heavy cloud database (like Pinecone) adds unnecessary latency. FAISS provides sub-millisecond retrieval speeds for this scale.

### 3. Embeddings: HuggingFace (`all-MiniLM-L6-v2`)
- **Why?** This model is the industry standard for lightweight sentence embeddings. It maps sentences to a 384-dimensional dense vector space and runs fast on CPUs, making the app accessible on any machine without a GPU.

### 4. Orchestration: LangChain
- **Why?** LangChain handles the complex plumbing of document loading, text splitting, and LLM interaction, allowing for modular and maintainable code.

## 💻 Setup & Run Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/gabrru-224/HUMANAI.git
   cd HUMANAI

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt

3. **Configure Environment: Create a .env file and add your API key:**
   ```bash
   GOOGLE_API_KEY=your_api_key_here

4. **Run the App:**
   ```bash
   streamlit run app.py

    OR(if above is not working i.e., streamlit is not set in global)

   ```bash
   python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none


## ⚠️ Limitations
The bot relies on the visual text of the website; highly dynamic JavaScript-rendered content (like Single Page Apps) might require a headless browser (e.g., Selenium) for deeper extraction.
