from loaders.pdf_loader import PDFLoader
from services.vector_db import VectorDB
from services.hybrid_retriever import HybridRetriever
from services.reranker import Reranker

import os


def main():

    print("=" * 70)
    print("LEVEL 3 - TASK 3")
    print("RERANKING TEST")
    print("=" * 70)

    # ==========================================================
    # FIND PDF FILES
    # ==========================================================

    data_folder = "./data"

    pdf_files = []

    for filename in os.listdir(data_folder):

        if filename.lower().endswith(".pdf"):

            pdf_files.append(
                os.path.join(
                    data_folder,
                    filename
                )
            )

    print(
        f"\nPDF files found: {len(pdf_files)}"
    )

    if not pdf_files:

        print(
            "ERROR: No PDF files found."
        )

        return

    # ==========================================================
    # LOAD PDFs
    # ==========================================================

    documents = (
        PDFLoader.load_multiple_pdfs(
            pdf_files
        )
    )

    print(
        f"\nLoaded {len(documents)} pages."
    )

    # ==========================================================
    # VECTOR DATABASE
    # ==========================================================

    print(
        "\nCreating vector database..."
    )

    vector_db = (
        VectorDB.create(
            documents
        )
    )

    # ==========================================================
    # HYBRID RETRIEVER
    # ==========================================================

    print(
        "\nCreating hybrid retriever..."
    )

    hybrid_retriever = (
        HybridRetriever(
            vector_db,
            top_k=10,
            vector_k=10,
            keyword_k=10
        )
    )

    # ==========================================================
    # RERANKER
    # ==========================================================

    reranker = Reranker(
        top_k=3
    )

    # ==========================================================
    # TEST QUESTIONS
    # ==========================================================

    questions = [

        "What is Ganavi's CGPA?",

        "What is Ganavi's branch?",

        "What is Sachin's education?",

        "What skills are mentioned in Sachin's resume?",

        "What college is Ganavi studying at?"

    ]

    # ==========================================================
    # TEST EACH QUESTION
    # ==========================================================

    for question in questions:

        print("\n")
        print("#" * 70)
        print(
            "QUESTION:",
            question
        )
        print("#" * 70)

        # ------------------------------------------------------
        # HYBRID RETRIEVAL
        # ------------------------------------------------------

        retrieved_documents = (
            hybrid_retriever.invoke(
                question
            )
        )

        print(
            f"\nHybrid Retriever returned: "
            f"{len(retrieved_documents)} documents"
        )

        # ------------------------------------------------------
        # RERANK
        # ------------------------------------------------------

        reranked_documents = (
            reranker.rerank(
                question,
                retrieved_documents
            )
        )

        print(
            "\nFINAL TOP 3:"
        )

        for index, document in enumerate(
            reranked_documents,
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

            print(
                f"\nResult {index}: "
                f"{source} | Page {page}"
            )

            print(
                document.page_content[:500]
            )

    # ==========================================================
    # FINAL RESULT
    # ==========================================================

    print("\n")
    print("=" * 70)
    print("LEVEL 3 - TASK 3 TEST COMPLETE")
    print("=" * 70)

    print(
        "\nPipeline successfully tested:"
    )

    print(
        "Question"
    )

    print(
        "   ↓"
    )

    print(
        "Hybrid Retriever"
    )

    print(
        "   ↓"
    )

    print(
        "Top 10"
    )

    print(
        "   ↓"
    )

    print(
        "Reranker"
    )

    print(
        "   ↓"
    )

    print(
        "Top 3"
    )

    print(
        "   ↓"
    )

    print(
        "LLM"
    )


if __name__ == "__main__":

    main()