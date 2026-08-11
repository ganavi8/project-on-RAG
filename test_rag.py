import os
import time
import tempfile

from loaders.pdf_loader import PDFLoader
from services.vector_db import VectorDB
from services.rag import RAGService


# ==========================================================
# CONFIGURATION
# ==========================================================

PDF_FOLDER = "./data"

TEST_CASES = [

    {
        "question": "What is Ganavi's CGPA?",
        "expected_source": "GANAVI V C.pdf",
        "expected_keyword": "9"
    },

    {
        "question": "What is Ganavi's education?",
        "expected_source": "GANAVI V C.pdf",
        "expected_keyword": "Artificial Intelligence"
    },

    {
        "question": "What is Sachin's education?",
        "expected_source": "Sachin V C- Resume.pdf",
        "expected_keyword": "MBA"
    },

    {
        "question": "What is Sachin's MBA CGPA?",
        "expected_source": "Sachin V C- Resume.pdf",
        "expected_keyword": "8.7"
    },

    {
        "question": "Compare Ganavi and Sachin's education.",
        "expected_source": None,
        "expected_keyword": "Ganavi"
    },

    {
        "question": "What is the capital of France?",
        "expected_source": None,
        "expected_keyword": None
    }
]


# ==========================================================
# LOAD PDFs
# ==========================================================

def load_documents():

    pdf_paths = []

    for filename in os.listdir(
        PDF_FOLDER
    ):

        if filename.lower().endswith(
            ".pdf"
        ):

            pdf_paths.append(
                os.path.join(
                    PDF_FOLDER,
                    filename
                )
            )

    if not pdf_paths:

        raise FileNotFoundError(
            f"No PDFs found in {PDF_FOLDER}"
        )

    print()
    print("=" * 70)
    print("LOADING PDFs")
    print("=" * 70)

    documents = PDFLoader.load_multiple_pdfs(
        pdf_paths
    )

    print(
        f"Loaded {len(documents)} pages."
    )

    return documents


# ==========================================================
# CREATE VECTOR DATABASE
# ==========================================================

def create_rag():

    documents = load_documents()

    print()
    print("=" * 70)
    print("CREATING VECTOR DATABASE")
    print("=" * 70)

    vector_db = VectorDB.create(
        documents,
        chunk_size=500,
        chunk_overlap=50
    )

    chain = RAGService.create_chain(
        vector_db,
        top_k=3
    )

    return chain


# ==========================================================
# CHECK SOURCE
# ==========================================================

def check_source(
    documents,
    expected_source
):

    if expected_source is None:

        return True

    for document in documents:

        source = document.metadata.get(
            "source",
            ""
        )

        if source == expected_source:

            return True

    return False


# ==========================================================
# CHECK KEYWORD
# ==========================================================

def check_keyword(
    answer,
    expected_keyword
):

    if expected_keyword is None:

        return True

    return (
        expected_keyword.lower()
        in answer.lower()
    )


# ==========================================================
# RUN TEST
# ==========================================================

def run_test(
    chain,
    test_case,
    index
):

    question = test_case[
        "question"
    ]

    expected_source = (
        test_case[
            "expected_source"
        ]
    )

    expected_keyword = (
        test_case[
            "expected_keyword"
        ]
    )

    print()
    print("-" * 70)
    print(
        f"TEST {index}"
    )
    print("-" * 70)

    print(
        "Question:",
        question
    )

    start = time.perf_counter()

    try:

        response = chain.invoke(
            {
                "input": question
            }
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        answer = response.get(
            "answer",
            ""
        )

        documents = response.get(
            "context",
            []
        )

        # --------------------------------------------------
        # Check source
        # --------------------------------------------------

        source_passed = check_source(
            documents,
            expected_source
        )

        # --------------------------------------------------
        # Check answer keyword
        # --------------------------------------------------

        keyword_passed = check_keyword(
            answer,
            expected_keyword
        )

        # --------------------------------------------------
        # Overall
        # --------------------------------------------------

        passed = (
            source_passed
            and
            keyword_passed
        )

        print()
        print(
            "Answer:"
        )

        print(
            answer
        )

        print()
        print(
            "Retrieved Sources:"
        )

        for document in documents:

            source = document.metadata.get(
                "source",
                "Unknown"
            )

            page = document.metadata.get(
                "page",
                "Unknown"
            )

            print(
                f"  - {source} "
                f"(Page {page})"
            )

        print()
        print(
            "Source Check:",
            "PASS" if source_passed else "FAIL"
        )

        print(
            "Keyword Check:",
            "PASS" if keyword_passed else "FAIL"
        )

        print(
            f"Response Time: {elapsed:.3f}s"
        )

        print()
        print(
            "RESULT:",
            "✅ PASS" if passed else "❌ FAIL"
        )

        return {
            "passed": passed,
            "time": elapsed
        }

    except Exception as e:

        print()
        print(
            "ERROR:",
            e
        )

        return {
            "passed": False,
            "time": 0
        }


# ==========================================================
# MAIN EVALUATION
# ==========================================================

def main():

    print()
    print("=" * 70)
    print("MULTI-PDF RAG EVALUATION")
    print("=" * 70)

    chain = create_rag()

    total = len(
        TEST_CASES
    )

    passed = 0

    total_time = 0

    results = []

    for index, test_case in enumerate(
        TEST_CASES,
        start=1
    ):

        result = run_test(
            chain,
            test_case,
            index
        )

        results.append(
            result
        )

        if result["passed"]:

            passed += 1

        total_time += (
            result["time"]
        )

    # ======================================================
    # SUMMARY
    # ======================================================

    accuracy = (
        passed / total * 100
    )

    average_time = (
        total_time / total
    )

    print()
    print("=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print(
        f"Total Tests   : {total}"
    )

    print(
        f"Passed Tests  : {passed}"
    )

    print(
        f"Failed Tests  : {total - passed}"
    )

    print(
        f"Accuracy      : {accuracy:.2f}%"
    )

    print(
        f"Average Time  : {average_time:.3f}s"
    )

    print("=" * 70)

    if accuracy >= 90:

        print(
            "🏆 Excellent RAG performance!"
        )

    elif accuracy >= 75:

        print(
            "👍 Good performance, "
            "but retrieval can be improved."
        )

    else:

        print(
            "⚠️ Retrieval needs improvement."
        )


if __name__ == "__main__":

    main()