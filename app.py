import streamlit as st
import os
from dotenv import load_dotenv

# --- 1. CONFIGURATION ---
load_dotenv()
st.set_page_config(page_title="AI Chatbot", page_icon="🤖")
st.title("🤖 AI Website Assistant")

# --- 2. IMPORTS ---
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage
import bs4 # Needed for the clean-up logic

# --- 3. HELPER FUNCTIONS ---
def get_clean_text(msg_content):
    if isinstance(msg_content, list):
        return "".join([item.get("text", "") for item in msg_content if isinstance(item, dict)])
    return str(msg_content)

# --- 4. SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# --- 5. SIDEBAR ---
with st.sidebar:
    st.header("Settings")
    if "GOOGLE_API_KEY" in os.environ:
        st.success("✅ API Key loaded")
    else:
        api_key = st.text_input("Google API Key", type="password")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
    
    url = st.text_input("Website URL")
    
    if st.button("Index Website"):
        if not url:
            st.error("Please enter a URL.")
        elif "GOOGLE_API_KEY" not in os.environ:
            st.error("Missing API Key.")
        else:
            with st.spinner("Indexing..."):
                try:
                    # ASSIGNMENT REQUIREMENT: Remove nav/header/footer
                    # We use SoupStrainer to targeted extraction
                    loader = WebBaseLoader(
                        url,
                        bs_kwargs=dict(
                            parse_only=bs4.SoupStrainer(
                                class_=lambda x: x != "nav" and x != "header" and x != "footer"
                            )
                        )
                    )
                    docs = loader.load()
                    
                    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                    splits = splitter.split_documents(docs)
                    
                    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                    st.session_state.vector_store = FAISS.from_documents(splits, embeddings)
                    st.success("Indexed Successfully!")
                except Exception as e:
                    st.error(f"Error: {e}")

# --- 6. CHAT INTERFACE ---
if st.session_state.vector_store:
    for msg in st.session_state.chat_history:
        st.chat_message(msg.type).write(get_clean_text(msg.content))
    
    if query := st.chat_input("Ask a question..."):
        st.chat_message("human").write(query)
        
        with st.chat_message("ai"):
            with st.spinner("Thinking..."):
                try:
                    retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                    relevant_docs = retriever.invoke(query)
                    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
                    
                    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
                    
                    # ASSIGNMENT REQUIREMENT: Strict Grounding
                    prompt = f"""
                    You are a helpful assistant. Answer the question strictly based on the context below.
                    If the answer is not in the context, say exactly: "The answer is not available on the provided website."
                    
                    Context:
                    {context_text}
                    
                    Question: 
                    {query}
                    """
                    
                    response = llm.invoke(prompt)
                    final_answer = get_clean_text(response.content)
                    st.write(final_answer)
                    
                    st.session_state.chat_history.append(HumanMessage(content=query))
                    st.session_state.chat_history.append(AIMessage(content=final_answer))
                    
                except Exception as e:
                    st.error(f"Error: {e}")
else:
    st.info("👈 Enter a URL in the sidebar to start.")