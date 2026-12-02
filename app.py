import os
import streamlit as st 
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Zyro Dynamics HR Help Desk", page_icon="💬")

# ---------------------------------------------------------------
# Secrets -> environment variables (set BEFORE LangChain/LangSmith are used)
# ---------------------------------------------------------------
try:
    for key in ["GROQ_API_KEY", "LANGSMITH_API_KEY"]:
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except Exception:
    pass  # no secrets file (e.g. local run using environment variables)

if os.environ.get("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_TRACING"] = "true"        # LangSmith traces (Q6)
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ.setdefault("LANGSMITH_PROJECT", "zyro-hr-helpdesk")

if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it in the app's Secrets settings.")
    st.stop()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable

# ---------------------------------------------------------------
# Settings (same as the Kaggle notebook)
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = next(
    (os.path.join(BASE_DIR, d) for d in os.listdir(BASE_DIR)
     if d.lower() in ("data", "zyro-dynamics-data")
     and os.path.isdir(os.path.join(BASE_DIR, d))),
    os.path.join(BASE_DIR, "data"),
)

LLM_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# ---------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------
GUARDIAL_PROMPT = ChatPromptTemplate.from_template("""
You are a classifier for the HR help desk of Zyro Dynamics.
Decide whether the question is about Zyro Dynamics' own HR policies,
such as leave, work from home, code of conduct, compensation and benefits,
travel and expenses, notice period, ESOP, or IT and data security rules for employees.

Reply NOT_IN_SCOPE if the question is about:
- another company's policies or products
- general knowledge, sports, news, or anything unrelated to HR
- Zyro Dynamics' business details, such as revenue or competitors

Respond with exactly one word: IN_SCOPE or NOT_IN_SCOPE.

Question: {question}
""")

RAG_PROMPT = ChatPromptTemplate.from_template("""
You are the HR Assistant Chatbot for Zyro Dynamics. You are assigned to answer
questions related to HR policies. Answer using the context provided from the
policy documents. Read all of the context carefully.
Do not add general knowledge or assumptions.
Never say a policy has no limit unless the context clearly says so.
If you have not found the related information in the context, say
"I am Sorry currently I am not able to answer your question i will work and answer you question".

context: {context}

question: {question}
""")

REFUSAL_MESSAGE = (
    "I'm an HR assistance chatbot and can answer question related to HR policies. "
    "Sorry..! I don't have information to answer your question if you have any "
    "other question related to HR policies please ask me"
)


# ---------------------------------------------------------------
# Build the pipeline once (cached between reruns)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading HR policies... (the first start takes a minute)")
def build_pipeline():
    documents = PyPDFDirectoryLoader(DATA_DIR, recursive=True).load()
    if not documents:
        raise FileNotFoundError(f"No PDFs found in {DATA_DIR}")
    n_pdfs = len({d.metadata.get("source") for d in documents})

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 12, "fetch_k": 40, "lambda_mult": 0.8},
    )

    guard_llm = ChatGroq(model=LLM_MODEL, temperature=0)
    answer_llm = ChatGroq(model=LLM_MODEL, temperature=0.7, max_tokens=500)

    guardrail_chain = GUARDIAL_PROMPT | guard_llm | StrOutputParser()
    answer_chain = RAG_PROMPT | answer_llm | StrOutputParser()
    return retriever, guardrail_chain, answer_chain, n_pdfs, len(chunks)


try:
    retriever, guardrail_chain, answer_chain, n_pdfs, n_chunks = build_pipeline()
except Exception as e:
    st.error(f"Could not start the app: {e}")
    st.stop()


@traceable(name="ask_bot")
def ask_bot(question: str):
    verdict = guardrail_chain.invoke({"question": question}).strip().upper()
    if "NOT_IN_SCOPE" in verdict:
        return {"answer": REFUSAL_MESSAGE, "sources": []}

    docs = retriever.invoke(question)
    context = ".\n\n".join(d.page_content for d in docs)
    answer = answer_chain.invoke({"context": context, "question": question})

    sources, seen = [], set()
    for d in docs:
        name = os.path.basename(d.metadata.get("source", "unknown"))
        page = d.metadata.get("page", 0) + 1          # PDF pages start at 1
        if (name, page) not in seen:
            seen.add((name, page))
            sources.append({"file": name, "page": page, "text": d.page_content})
    return {"answer": answer, "sources": sources}


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
st.title("💬 Zyro Dynamics HR Help Desk")
st.caption("Ask questions about HR policies. Every answer shows its sources.")
st.sidebar.caption(f"{n_pdfs} policy PDFs · {n_chunks} chunks loaded")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"**{s['file']}**, page {s['page']}")
                st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources", []))

question = st.chat_input("Ask an HR policy question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policies..."):
            try:
                result = ask_bot(question)
            except Exception as e:
                msg = str(e).lower()
                if "429" in msg or "rate limit" in msg:
                    result = {
                        "answer": "The AI service is busy (rate limit). "
                                  "Please wait about a minute and try again.",
                        "sources": [],
                    }
                else:
                    result = {"answer": f"Something went wrong: {e}", "sources": []}
        st.markdown(result["answer"])
        show_sources(result["sources"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )
