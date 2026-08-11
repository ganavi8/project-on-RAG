import os
import shutil
import time
from itertools import product

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from prompts.prompt import RAG_PROMPT
from config import GROQ_API_KEY


PDF_PATH = r"C:\Users\GANAVI V C\OneDrive\Desktop\project on RAG\data\GANAVI V C.pdf"

BENCHMARK_DIR = "benchmark_dbs"

K = 3


EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
]

LLM_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

CHUNK_CONFIGS = [
    (1000, 150),
    (500, 50),
    (800, 100),
    (1500, 200),
]


BENCHMARK_QUESTIONS = [
    "What AI projects has Ganavi worked on?",
    "What is Ganavi's CGPA?",
    "What are the technical skills Ganavi have?",
    "What certifications does Ganavi have?",
    "What programming languages does Ganavi know?",
]


def safe_name(value):
    return (
        value.replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace(".", "_")
        .replace("-", "_")
    )


def load_and_split(chunk_size, chunk_overlap):

    loader = PyPDFLoader(PDF_PATH)

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks


def create_embeddings(model_name):

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def create_vector_database(
    embedding_model,
    chunk_size,
    chunk_overlap
):

    directory_name = (
        f"{safe_name(embedding_model)}"
        f"__chunk_{chunk_size}"
        f"__overlap_{chunk_overlap}"
    )

    db_path = os.path.join(
        BENCHMARK_DIR,
        directory_name
    )

    embeddings = create_embeddings(embedding_model)

    if os.path.exists(db_path):

        return Chroma(
            persist_directory=db_path,
            embedding_function=embeddings
        )

    os.makedirs(BENCHMARK_DIR, exist_ok=True)

    chunks = load_and_split(
        chunk_size,
        chunk_overlap
    )

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )

    return db


def create_llm(model_name):

    return ChatGroq(
        model=model_name,
        api_key=GROQ_API_KEY,
        temperature=0
    )


def create_chain(
    vector_db,
    llm_model
):

    retriever = vector_db.as_retriever(
        search_kwargs={"k": K}
    )

    llm = create_llm(llm_model)

    document_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=RAG_PROMPT
    )

    chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    return chain


def run_single_configuration(
    embedding_model,
    llm_model,
    chunk_size,
    chunk_overlap
):

    vector_db = create_vector_database(
        embedding_model,
        chunk_size,
        chunk_overlap
    )

    chain = create_chain(
        vector_db,
        llm_model
    )

    times = []

    answers = []

    for question in BENCHMARK_QUESTIONS:

        start = time.perf_counter()

        response = chain.invoke(
            {
                "input": question
            }
        )

        end = time.perf_counter()

        elapsed = end - start

        times.append(elapsed)

        answers.append(
            response.get("answer", "")
        )

    average_time = sum(times) / len(times)

    return {
        "Embedding": embedding_model,
        "LLM": llm_model,
        "Chunk Size": chunk_size,
        "Overlap": chunk_overlap,
        "Average Time": average_time,
        "Min Time": min(times),
        "Max Time": max(times),
        "Questions": len(times),
        "Answers": answers,
    }


def run_benchmark(progress_callback=None):

    results = []

    configurations = list(
        product(
            EMBEDDING_MODELS,
            LLM_MODELS,
            CHUNK_CONFIGS
        )
    )

    total = len(configurations)

    for index, configuration in enumerate(configurations):

        embedding_model = configuration[0]
        llm_model = configuration[1]

        chunk_size = configuration[2][0]
        chunk_overlap = configuration[2][1]

        if progress_callback:

            progress_callback(
                index + 1,
                total,
                embedding_model,
                llm_model,
                chunk_size,
                chunk_overlap
            )

        result = run_single_configuration(
            embedding_model,
            llm_model,
            chunk_size,
            chunk_overlap
        )

        results.append(result)

    results.sort(
        key=lambda x: x["Average Time"]
    )

    return results