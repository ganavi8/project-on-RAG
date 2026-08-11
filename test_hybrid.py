import os

from loaders.pdf_loader import PDFLoader
from services.vector_db import VectorDB
from services.hybrid_retriever import HybridRetriever


DATA_DIR = "data"


def main():

    print("=" * 70)
    print("LEVEL 3 - TASK 2")
    print("HYBRID RETRIEVAL TEST")
    print("=" * 70)

    # ----------------------------------------------------------
    # FIND PDF FILES
    # ----------------------------------------------------------

    pdf_files = [
        os.path.join(DATA_DIR, file)
        for file in os.listdir(DATA_DIR)
        if file.lower().endswith(".pdf")
    ]

    print()
    print("PDF files found:", len(pdf_files))

    if not pdf_files:
        print("ERROR: No PDF files found.")
        return

    # ----------------------------------------------------------
    # LOAD MULTIPLE PDFs
    # ----------------------------------------------------------

    documents = PDFLoader.load_multiple_pdfs(
        pdf_files
    )

    print()
    print("Loaded", len(documents), "pages.")

    if not documents:
        print("ERROR: No documents loaded.")
        return

    # ----------------------------------------------------------
    # CREATE VECTOR DATABASE
    # ----------------------------------------------------------

    print()
    print("Creating vector database...")

    try:

        vector_db = VectorDB.create(
            documents
        )

    except Exception as e:

        print()
        print("VectorDB error:")
        print(e)
        return

    # ----------------------------------------------------------
    # CREATE HYBRID RETRIEVER
    # ----------------------------------------------------------

    print()
    print("Creating hybrid retriever...")

    try:

        retriever = HybridRetriever(
            vector_db,
            top_k=5
        )

    except Exception as e:

        print()
        print("Hybrid Retriever error:")
        print(e)
        return

    # ----------------------------------------------------------
    # TEST QUESTIONS
    # ----------------------------------------------------------

    questions = [

        "What is Ganavi's CGPA?",

        "What is Ganavi's branch?",

        "What is Sachin's education?",

        "What skills are mentioned in Sachin's resume?",

        "What college is Ganavi studying at?"

    ]

    # ----------------------------------------------------------
    # RUN TESTS
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("HYBRID SEARCH RESULTS")
    print("=" * 70)

    for question in questions:

        print()
        print("-" * 70)
        print("QUESTION:", question)
        print("-" * 70)

        try:

            results = retriever.invoke(
                question
            )

            print(
                "Retrieved:",
                len(results),
                "documents"
            )

            for index, document in enumerate(
                results,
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

                print()
                print(
                    f"Result {index}: "
                    f"{source} | Page {page}"
                )

                print(
                    document.page_content[:300]
                    .replace("\n", " ")
                )

        except Exception as e:

            print()
            print("Retrieval error:")
            print(e)

    # ----------------------------------------------------------
    # FINAL RESULT
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("TASK 2 RESULT")
    print("=" * 70)

    print(
        "Hybrid retrieval test completed."
    )

    print(
        "Method: Keyword Search + Vector Search"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()