import os

# ===============================
# API KEYS
# ===============================

os.environ["OPENAI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""


# ===============================
# IMPORTS
# ===============================

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser

import os


# ===============================
# LOAD MULTIPLE PDFS
# ===============================

def load_pdfs(folder):

    documents = []

    for file in os.listdir(folder):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(folder, file))
            documents.extend(loader.load())

    return documents


documents = load_pdfs("PDF")


# ===============================
# SPLIT DOCUMENTS
# ===============================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)


# ===============================
# EMBEDDINGS + VECTOR STORE
# ===============================

embeddings = OpenAIEmbeddings()

vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k":3})


# ===============================
# LLM MODELS
# ===============================

openai_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

gemini_llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",  # Or "gemini-2.5-flash" if available in your region
    temperature=0
)


# ===============================
# GUARDRAIL PROMPT
# ===============================

guard_prompt = PromptTemplate(
    input_variables=["question"],
    template="""
You are a security guard for a PDF QA system.

Determine if the user question is related to the PDF documents.

Question:
{question}

Respond with ONLY:

VALID
or
INVALID
"""
)

guard_chain = guard_prompt | openai_llm | StrOutputParser()


# ===============================
# QA PROMPT
# ===============================

qa_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

If the answer is not present in context say:
"I cannot find this information in the documents."
"""
)


# ===============================
# PARALLEL LLM EXECUTION
# ===============================

openai_chain = qa_prompt | openai_llm | StrOutputParser()
gemini_chain = qa_prompt | gemini_llm | StrOutputParser()

parallel_chain = RunnableParallel(
    openai=openai_chain,
    gemini=gemini_chain
)


# ===============================
# JUDGE PROMPT
# ===============================

judge_prompt = PromptTemplate(
    input_variables=["openai", "gemini"],
    template="""
You are an AI judge.

Two models answered the same question.

Answer 1:
{openai}

Answer 2:
{gemini}

Select the BEST answer and return ONLY that answer.
"""
)

judge_chain = judge_prompt | openai_llm | StrOutputParser()


# ===============================
# MAIN LOOP
# ===============================

while True:

    question = input("\nAsk Question: ")

    # Guardrail Check
    validity = guard_chain.invoke({"question": question})

    if "INVALID" in validity:
        print("\n❌ Question not related to PDFs.")
        continue

    # Retrieve context
    docs = retriever.invoke(question)

    context = "\n".join([doc.page_content for doc in docs])

    # Run both LLMs
    answers = parallel_chain.invoke({
        "context": context,
        "question": question
    })

    openai_answer = answers["openai"]
    gemini_answer = answers["gemini"]

    # Judge selects best answer
    final_answer = judge_chain.invoke({
        "openai": openai_answer,
        "gemini": gemini_answer
    })

    print("\n✅ Final Answer:\n")
    print(final_answer)