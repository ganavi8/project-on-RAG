import streamlit as st
import tempfile
import os
import time

from loaders.pdf_loader import PDFLoader
from services.vector_db import VectorDB
from services.rag import RAGService

from config import (
    EMBEDDING_MODEL,
    MODEL_NAME
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Multi-PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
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


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("📚 Multi-PDF RAG")

    st.markdown("---")

    # ------------------------------------------------------
    # PDF UPLOAD
    # ------------------------------------------------------

    st.subheader("📂 Upload PDFs")

    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )


    # ------------------------------------------------------
    # TOP-K
    # ------------------------------------------------------

    st.markdown("---")

    st.subheader("🔎 Retrieval Configuration")

    top_k = st.slider(
        "Top-K Documents",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help="Number of document chunks retrieved for each question."
    )

    st.caption(
        f"Currently retrieving {top_k} chunks."
    )


    # ------------------------------------------------------
    # MODEL CONFIGURATION
    # ------------------------------------------------------

    st.markdown("---")

    st.subheader("🤖 Model Configuration")

    st.write("**Embedding Model**")

    st.code(
        EMBEDDING_MODEL
    )

    st.write("**Reasoning LLM**")

    st.code(
        MODEL_NAME
    )


    # ------------------------------------------------------
    # CLEAR CHAT
    # ------------------------------------------------------

    st.markdown("---")

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ==========================================================
# PROCESS UPLOADED PDFs
# ==========================================================

if uploaded_files:

    uploaded_names = [
        file.name
        for file in uploaded_files
    ]


    # Check whether new files were uploaded
    files_changed = (
        uploaded_names
        != st.session_state.uploaded_files
    )


    # Rebuild database if files changed
    if files_changed:

        with st.spinner(
            "Processing uploaded PDFs..."
        ):

            try:

                all_documents = []

                # Temporary directory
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


                        # Load PDF
                        documents = (
                            PDFLoader.load_pdf(
                                pdf_path
                            )
                        )

                        all_documents.extend(
                            documents
                        )


                # ------------------------------------------------
                # Create Vector Database
                # ------------------------------------------------

                st.session_state.vector_db = (
                    VectorDB.create(
                        all_documents,
                        chunk_size=500,
                        chunk_overlap=50
                    )
                )


                # ------------------------------------------------
                # Create RAG Chain
                # ------------------------------------------------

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

                # Clear old chat when PDFs change
                st.session_state.messages = []


                st.success(
                    f"Successfully processed "
                    f"{len(uploaded_files)} PDF(s)."
                )


            except Exception as e:

                st.error(
                    f"PDF processing error: {e}"
                )

                st.stop()


# ==========================================================
# UPDATE CHAIN WHEN TOP-K CHANGES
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
# SHOW UPLOADED FILES
# ==========================================================

st.title("📚 Multi-PDF Question Answering")

st.caption(
    "Upload multiple PDFs and ask questions across all documents."
)


if st.session_state.uploaded_files:

    st.subheader("📄 Uploaded Documents")

    for filename in (
        st.session_state.uploaded_files
    ):

        st.write(
            f"✅ {filename}"
        )

else:

    st.info(
        "👈 Upload one or more PDF files "
        "from the sidebar to start."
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

        # Display sources for assistant messages
        if (
            message["role"] == "assistant"
            and
            message.get("sources")
        ):

            st.markdown(
                "### 📚 Sources"
            )

            for source in message["sources"]:

                st.write(
                    f"• {source}"
                )


# ==========================================================
# USER QUESTION
# ==========================================================

question = st.chat_input(
    "Ask a question about your uploaded PDFs..."
)


if question:

    # ------------------------------------------------------
    # Check database
    # ------------------------------------------------------

    if st.session_state.vector_db is None:

        st.warning(
            "Please upload at least one PDF first."
        )

        st.stop()


    # ------------------------------------------------------
    # Display user message
    # ------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)


    # ------------------------------------------------------
    # Generate answer
    # ------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching PDFs and generating answer..."
        ):

            try:

                start_time = time.perf_counter()


                response = (
                    st.session_state.chain.invoke(
                        {
                            "input": question
                        }
                    )
                )


                end_time = time.perf_counter()


                response_time = (
                    end_time - start_time
                )


                # ------------------------------------------------
                # Answer
                # ------------------------------------------------

                answer = response.get(
                    "answer",
                    "No answer generated."
                )


                st.markdown(answer)


                # ------------------------------------------------
                # Extract sources
                # ------------------------------------------------

                source_list = []

                retrieved_documents = (
                    response.get(
                        "context",
                        []
                    )
                )


                for document in (
                    retrieved_documents
                ):

                    metadata = (
                        document.metadata
                    )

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
                            f"{source} — "
                            f"Page {page}"
                        )

                    else:

                        citation = source


                    if citation not in source_list:

                        source_list.append(
                            citation
                        )


                # ------------------------------------------------
                # Display sources
                # ------------------------------------------------

                st.markdown("---")

                st.subheader(
                    "📚 Sources"
                )


                if source_list:

                    for source in source_list:

                        st.write(
                            f"• {source}"
                        )

                else:

                    st.write(
                        "No source information available."
                    )


                # ------------------------------------------------
                # Performance
                # ------------------------------------------------

                st.markdown("---")

                st.caption(
                    f"⏱️ Response Time: "
                    f"{response_time:.3f} seconds"
                )

                st.caption(
                    f"🔎 Top-K: {top_k}"
                )

                st.caption(
                    f"🧠 Embedding: "
                    f"{EMBEDDING_MODEL}"
                )

                st.caption(
                    f"🤖 Reasoning LLM: "
                    f"{MODEL_NAME}"
                )


                # ------------------------------------------------
                # Store assistant response
                # ------------------------------------------------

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

                print(e)