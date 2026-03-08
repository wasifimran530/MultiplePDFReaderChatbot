import os

# ===============================
# API KEYS
# ===============================

os.environ["OPENAI_API_KEY"] = ""
# ===============================
# IMPORTS
# ===============================
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
import os

# Set your API Key if not in environment variables
# os.environ["OPENAI_API_KEY"] = "your-key-here"

# ===============================
# LOAD MULTIPLE PDFS
# ===============================
def load_pdfs(folder):
    documents = []
    if not os.path.exists(folder):
        print(f"Error: Folder '{folder}' not found.")
        return []
    for file in os.listdir(folder):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(folder, file))
            documents.extend(loader.load())
    return documents

documents = load_pdfs("PDF")

# ===============================
# SPLIT DOCUMENTS
# ===============================
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)

# ===============================
# EMBEDDINGS + VECTOR STORE
# ===============================
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ===============================
# LLM MODEL
# ===============================
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ===============================
# PROMPTS
# ===============================
guard_prompt = PromptTemplate.from_template("""
You are a security guard for a PDF QA system.
Determine if the user question is related to the PDF documents.
Question: {question}
Respond with ONLY: VALID or INVALID
""")

qa_prompt = PromptTemplate.from_template("""
Answer the question using ONLY the context below.
Context: {context}
Question: {question}
If the answer is not present in context say: "I cannot find this information in the documents."
""")

# ===============================
# CHAINS
# ===============================
guard_chain = guard_prompt | llm | StrOutputParser()
qa_chain = qa_prompt | llm | StrOutputParser()

# ===============================
# MAIN LOOP
# ===============================
while True:
    question = input("\nAsk Question: ")
    if question.lower() in ["exit", "quit"]: break

    # 1. Guardrail Check
    validity = guard_chain.invoke({"question": question})
    if "INVALID" in validity.upper():
        print("\n❌ Question not related to PDFs.")
        continue

    # 2. Retrieve context
    docs = retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in docs])

    # 3. Generate Answer
    final_answer = qa_chain.invoke({"context": context, "question": question})

    print("\n✅ Final Answer:\n")
    print(final_answer)