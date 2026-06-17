from uuid import uuid4

from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
CHUNK_SIZE = 1000
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTORSTORE_DIR = Path(__file__).parent / "resources/vectorstore"
COLLECTION_NAME = "real_estate"

llm = None
vector_store = None


def initialize_components():
    global llm, vector_store
    if llm is None:
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.9, max_tokens=500)

    if vector_store is None:
        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code": False}
        )
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=ef,
            persist_directory=str(VECTORSTORE_DIR)
        )


def process_urls(urls):
    global llm, vector_store

    yield "Initializing Components..."
    llm = None
    vector_store = None
    initialize_components()
    vector_store.reset_collection()

    yield "Loading Data..."
    loader = UnstructuredURLLoader(
        urls=urls,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
    )
    data = loader.load()

    yield "Splitting text into chunks..."
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=CHUNK_SIZE
    )
    docs = text_splitter.split_documents(data)

    yield "Adding chunks to vector database..."
    uuids = [str(uuid4()) for _ in range(len(docs))]
    vector_store.add_documents(docs, ids=uuids)
    yield f"✅ Added {len(docs)} documents to vector store successfully!"


def generate_answer(query):
    initialize_components()

    if vector_store:
        retriever = vector_store.as_retriever()

        prompt = ChatPromptTemplate.from_template("""
        Answer the question based only on the following context.
        Be specific and include any dates, numbers, or statistics mentioned.

        Context:
        {context}

        Question: {question}

        Answer:
        """)

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        def get_sources(docs):
            return ", ".join(set(doc.metadata.get("source", "") for doc in docs))

        retrieved_docs = retriever.invoke(query)
        context = format_docs(retrieved_docs)
        sources = get_sources(retrieved_docs)

        chain = (
            {"context": lambda _: context, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        answer = chain.invoke(query)
        return answer, sources
    else:
        raise RuntimeError("Vector store not initialized.")