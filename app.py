import streamlit as st
import tempfile
import os
import time

from loaders.pdf_loader import PDFLoader
from services.vector_db import VectorDB
from services.rag import (
    RAGService,
    PersonAwareRetriever
)

from config import (
    EMBEDDING_MODEL,
    MODEL_NAME
)


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Multi-PDF RAG Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>

    /* Main background */

    .stApp {
        background: #0e1117;
    }

    /* Sidebar */

    section[data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263244;
    }

    /* Main title */

    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 16px;
        margin-bottom: 25px;
    }

    /* Metric cards */

    .metric-card {
        background: #151b26;
        border: 1px solid #263244;
        border-radius: 14px;
        padding: 18px;
        text-align: center;
        margin-bottom: 10px;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
    }

    .metric-label {
        color: #9ca3af;
        font-size: 13px;
    }

    /* Document cards */

    .document-card {
        background: #151b26;
        border: 1px solid #263244;
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 10px;
    }

    .document-name {
        font-weight: 600;
        font-size: 15px;
    }

    .document-status {
        color: #34d399;
        font-size: 13px;
    }

    /* Source cards */

    .source-card {
        background: #111827;
        border-left: 4px solid #6366f1;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
    }

    /* Chat */

    [data-testid="stChatMessage"] {
        border-radius: 12px;
    }

    /* Hide default Streamlit footer */

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "chain" not in st.session_state:
    st.session_state.chain = None

if "current_top_k" not in st.session_state:
    st.session_state.current_top_k = 3

if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = {
        "response_time": 0,
        "retrieved_chunks": 0
    }


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        "## 📚 Multi-PDF RAG"
    )

    st.caption(
        "AI-powered document intelligence"
    )

    st.markdown("---")

    # ======================================================
    # UPLOAD
    # ======================================================

    st.subheader("📂 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    # ======================================================
    # RETRIEVAL
    # ======================================================

    st.markdown("---")

    st.subheader("🔎 Retrieval")

    top_k = st.slider(
        "Top-K chunks",
        min_value=1,
        max_value=10,
        value=st.session_state.current_top_k,
        step=1
    )

    st.caption(
        f"{top_k} chunks will be used."
    )

    # ======================================================
    # MODEL
    # ======================================================

    st.markdown("---")

    st.subheader("🤖 AI Configuration")

    st.caption("Embedding Model")

    st.code(
        EMBEDDING_MODEL
    )

    st.caption("Reasoning Model")

    st.code(
        MODEL_NAME
    )

    # ======================================================
    # CLEAR
    # ======================================================

    st.markdown("---")

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ==========================================================
# PROCESS PDFs
# ==========================================================

if uploaded_files:

    uploaded_names = [
        file.name
        for file in uploaded_files
    ]

    files_changed = (
        uploaded_names
        != st.session_state.uploaded_files
    )

    if files_changed:

        with st.spinner(
            "📚 Indexing your documents..."
        ):

            try:

                all_documents = []

                with tempfile.TemporaryDirectory() as temp_dir:

                    for uploaded_file in uploaded_files:

                        pdf_path = os.path.join(
                            temp_dir,
                            uploaded_file.name
                        )

                        with open(
                            pdf_path,
                            "wb"
                        ) as f:

                            f.write(
                                uploaded_file.getbuffer()
                            )

                        documents = PDFLoader.load_pdf(
                            pdf_path
                        )

                        all_documents.extend(
                            documents
                        )

                # --------------------------------------------------
                # Vector database
                # --------------------------------------------------

                st.session_state.vector_db = (
                    VectorDB.create(
                        all_documents,
                        chunk_size=500,
                        chunk_overlap=50
                    )
                )

                # --------------------------------------------------
                # RAG
                # --------------------------------------------------

                st.session_state.chain = (
                    RAGService.create_chain(
                        st.session_state.vector_db,
                        top_k
                    )
                )

                st.session_state.uploaded_files = (
                    uploaded_names
                )

                st.session_state.current_top_k = (
                    top_k
                )

                st.session_state.messages = []

                st.success(
                    f"Indexed {len(uploaded_files)} PDF(s)."
                )

            except Exception as e:

                st.error(
                    f"PDF processing error: {e}"
                )

                st.stop()


# ==========================================================
# UPDATE TOP-K
# ==========================================================

if (
    st.session_state.vector_db is not None
    and
    top_k != st.session_state.current_top_k
):

    st.session_state.chain = (
        RAGService.create_chain(
            st.session_state.vector_db,
            top_k
        )
    )

    st.session_state.current_top_k = top_k


# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    '<div class="main-title">📚 Multi-PDF RAG Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions across multiple PDF documents using '
    'semantic retrieval and grounded AI.'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================================
# DASHBOARD METRICS
# ==========================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">
                {len(st.session_state.uploaded_files)}
            </div>
            <div class="metric-label">
                Documents
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">
                {st.session_state.last_metrics["retrieved_chunks"]}
            </div>
            <div class="metric-label">
                Last Retrieved
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">
                {top_k}
            </div>
            <div class="metric-label">
                Top-K
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col4:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">
                {st.session_state.last_metrics["response_time"]:.2f}s
            </div>
            <div class="metric-label">
                Response Time
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================================
# DOCUMENTS
# ==========================================================

if st.session_state.uploaded_files:

    st.markdown("---")

    st.subheader(
        "📄 Indexed Documents"
    )

    document_columns = st.columns(
        min(
            len(st.session_state.uploaded_files),
            3
        )
    )

    for index, filename in enumerate(
        st.session_state.uploaded_files
    ):

        with document_columns[
            index % len(document_columns)
        ]:

            st.markdown(
                f"""
                <div class="document-card">
                    <div class="document-name">
                        📄 {filename}
                    </div>
                    <div class="document-status">
                        ● Indexed and searchable
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==========================================================
# DEBUG RETRIEVAL
# ==========================================================

with st.expander(
    "🔍 Retrieval Inspector"
):

    st.caption(
        "Inspect the exact evidence retrieved before "
        "the LLM generates an answer."
    )

    debug_question = st.text_input(
        "Question",
        value="What is Ganavi's CGPA?",
        key="debug_question"
    )

    debug_k = st.number_input(
        "Chunks",
        min_value=1,
        max_value=10,
        value=3,
        step=1
    )

    if st.button(
        "Inspect Evidence",
        use_container_width=True
    ):

        if st.session_state.vector_db is None:

            st.warning(
                "Upload PDFs first."
            )

        else:

            try:

                debug_start = time.perf_counter()

                debug_retriever = (
                    PersonAwareRetriever(
                        st.session_state.vector_db,
                        debug_k
                    )
                )

                debug_docs = (
                    debug_retriever.invoke(
                        debug_question
                    )
                )

                debug_time = (
                    time.perf_counter()
                    - debug_start
                )

                st.success(
                    f"{len(debug_docs)} chunks retrieved"
                )

                st.caption(
                    f"Retrieval time: "
                    f"{debug_time:.3f} seconds"
                )

                for i, document in enumerate(
                    debug_docs,
                    start=1
                ):

                    source = document.metadata.get(
                        "source",
                        "Unknown"
                    )

                    page = document.metadata.get(
                        "page",
                        "Unknown"
                    )

                    with st.expander(
                        f"Result {i} — {source} — Page {page}"
                    ):

                        st.write(
                            document.page_content
                        )

            except Exception as e:

                st.error(
                    f"Retrieval error: {e}"
                )


# ==========================================================
# CHAT HISTORY
# ==========================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and
            message.get("sources")
        ):

            st.markdown(
                "**📚 Sources**"
            )

            for source in message["sources"]:

                st.markdown(
                    f"""
                    <div class="source-card">
                        📄 {source}
                    </div>
                    """,
                    unsafe_allow_html=True
                )


# ==========================================================
# CHAT INPUT
# ==========================================================

question = st.chat_input(
    "Ask anything about your uploaded documents..."
)


# ==========================================================
# QUESTION PROCESSING
# ==========================================================

if question:

    if st.session_state.vector_db is None:

        st.warning(
            "Please upload at least one PDF first."
        )

        st.stop()

    # ======================================================
    # USER MESSAGE
    # ======================================================

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(
            question
        )

    # ======================================================
    # ASSISTANT
    # ======================================================

    with st.chat_message("assistant"):

        with st.spinner(
            "🧠 Searching documents..."
        ):

            try:

                start_time = (
                    time.perf_counter()
                )

                response = (
                    st.session_state.chain.invoke(
                        {
                            "input": question
                        }
                    )
                )

                response_time = (
                    time.perf_counter()
                    - start_time
                )

                answer = response.get(
                    "answer",
                    "No answer generated."
                )

                retrieved_documents = (
                    response.get(
                        "context",
                        []
                    )
                )

                # ==================================================
                # DISPLAY ANSWER
                # ==================================================

                st.markdown(
                    answer
                )

                # ==================================================
                # SOURCES
                # ==================================================

                source_list = []

                for document in retrieved_documents:

                    metadata = document.metadata

                    source = metadata.get(
                        "source",
                        "Unknown PDF"
                    )

                    page = metadata.get(
                        "page",
                        None
                    )

                    if page is not None:

                        citation = (
                            f"{source} — Page {page}"
                        )

                    else:

                        citation = source

                    if citation not in source_list:

                        source_list.append(
                            citation
                        )

                # ==================================================
                # SOURCE SECTION
                # ==================================================

                if source_list:

                    st.markdown("---")

                    st.markdown(
                        "### 📚 Sources"
                    )

                    for source in source_list:

                        st.markdown(
                            f"""
                            <div class="source-card">
                                📄 {source}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                # ==================================================
                # EVIDENCE VIEWER
                # ==================================================

                if retrieved_documents:

                    with st.expander(
                        "🔎 View Retrieved Evidence"
                    ):

                        for i, document in enumerate(
                            retrieved_documents,
                            start=1
                        ):

                            source = document.metadata.get(
                                "source",
                                "Unknown PDF"
                            )

                            page = document.metadata.get(
                                "page",
                                "Unknown"
                            )

                            st.markdown(
                                f"**Evidence {i} — "
                                f"{source} — Page {page}**"
                            )

                            st.write(
                                document.page_content
                            )

                            st.markdown("---")

                # ==================================================
                # METRICS
                # ==================================================

                st.caption(
                    f"⚡ Response: "
                    f"{response_time:.3f}s"
                )

                st.caption(
                    f"🔎 Retrieved: "
                    f"{len(retrieved_documents)} chunks"
                )

                # ==================================================
                # SAVE METRICS
                # ==================================================

                st.session_state.last_metrics = {
                    "response_time": response_time,
                    "retrieved_chunks": len(
                        retrieved_documents
                    )
                }

                # ==================================================
                # SAVE MESSAGE
                # ==================================================

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": source_list
                    }
                )

            except Exception as e:

                st.error(
                    f"Error: {e}"
                )

                print(
                    "RAG ERROR:",
                    e
                )