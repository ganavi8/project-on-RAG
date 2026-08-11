from langchain_community.document_loaders import PyPDFLoader
import os


class PDFLoader:

    @staticmethod
    def load_pdf(pdf_path: str):

        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        filename = os.path.basename(pdf_path)

        for document in documents:

            document.metadata["source"] = filename

            # PyPDFLoader uses zero-based page numbers
            if "page" in document.metadata:

                document.metadata["page"] = (
                    document.metadata["page"] + 1
                )

        return documents


    @staticmethod
    def load_multiple_pdfs(pdf_paths):

        all_documents = []

        for pdf_path in pdf_paths:

            documents = PDFLoader.load_pdf(
                pdf_path
            )

            all_documents.extend(documents)

        return all_documents