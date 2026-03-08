import streamlit as st
import os
import tempfile
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from dotenv import load_dotenv

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# ===============================
# PAGE CONFIG & STATE
# ===============================
st.set_page_config(page_title="Multi-PDF Brain", layout="wide")
st.title("🧠 Persistent Multi-PDF Chat")

# This stores the FAISS index so it doesn't disappear
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# This tracks which specific filenames have already been indexed
if "indexed_filenames" not in st.session_state:
    st.session_state.indexed_filenames = set()

# Initialize Chat History
msgs = StreamlitChatMessageHistory(key="chat_messages")

# ===============================
# SIDEBAR - UPLOAD
# ===============================
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Add PDF files (Previous ones are remembered)", 
        type="pdf", 
        accept_multiple_files=True
    )
    
    # Identify only the files that haven't been processed yet
    new_files = [f for f in uploaded_files if f.name not in st.session_state.indexed_filenames]

    if new_files:
        if st.button(f"Process {len(new_files)} New File(s)"):
            with st.spinner("Integrating new knowledge..."):
                all_new_chunks = []
                
                for uploaded_file in new_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.getvalue())
                        loader = PyPDFLoader(tmp.name)
                        docs = loader.load()
                        # Add metadata so the AI knows which file it's reading
                        for doc in docs:
                            doc.metadata["source_file"] = uploaded_file.name
                        
                        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                        all_new_chunks.extend(splitter.split_documents(docs))
                    os.remove(tmp.name)

                embeddings = OpenAIEmbeddings()
                
                # CRITICAL STEP: Merge instead of Replace
                if st.session_state.vectorstore is None:
                    # First time: Create the vectorstore
                    st.session_state.vectorstore = FAISS.from_documents(all_new_chunks, embeddings)
                else:
                    # Subsequent times: Add new vectors to the existing store
                    st.session_state.vectorstore.add_documents(all_new_chunks)
                
                # Mark as indexed
                for f in new_files:
                    st.session_state.indexed_filenames.add(f.name)
                
                st.success("Knowledge Base Updated!")

    # Show the "Brain Content"
    if st.session_state.indexed_filenames:
        st.write("---")
        st.subheader("Files in Memory:")
        for name in st.session_state.indexed_filenames:
            st.caption(f"✅ {name}")

# ===============================
# MAIN CHAT INTERFACE
# ===============================
# Display existing messages
for msg in msgs.messages:
    st.chat_message(msg.type).write(msg.content)

if question := st.chat_input("Ask about any of your uploaded files..."):
    st.chat_message("human").write(question)

    if not st.session_state.vectorstore:
        st.info("Please upload a PDF to start chatting.")
    else:
        # Retrieval logic
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 7})
        context_docs = retriever.invoke(question)
        
        # Build context string with source file names
        context = ""
        for d in context_docs:
            source = d.metadata.get("source_file", "Unknown")
            context += f"\n---\nFROM FILE [{source}]:\n{d.page_content}\n"

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a precise document assistant. 
            1. Use the Context to answer the question. 
            2. If multiple files are mentioned in context, synthesize the info.
            3. If the answer isn't in context, say so, but you may use general logic to explain the documents.
            4. Identify which file you are getting information from.
            
            Context:
            {context}"""),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ])

        chain = prompt | llm | StrOutputParser()
        
        chain_with_history = RunnableWithMessageHistory(
            chain,
            lambda session_id: msgs,
            input_messages_key="question",
            history_messages_key="history",
        )

        with st.chat_message("ai"):
            response = chain_with_history.invoke(
                {"question": question, "context": context},
                config={"configurable": {"session_id": "pdf_chat"}}
            )
            st.write(response)