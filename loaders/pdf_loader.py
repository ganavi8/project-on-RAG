from langchain_community.document_loaders import PyPDFLoader
import os
import re


class PDFLoader:

    @staticmethod
    def _extract_person_name(documents):

        """
        Try to identify the person's name from the
        first few pages of the PDF.
        """

        if not documents:
            return None

        # --------------------------------------------------
        # Combine first two pages
        # --------------------------------------------------

        text = ""

        for document in documents[:2]:

            text += " "
            text += document.page_content

        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        # ==================================================
        # Pattern 1: Explicit name labels
        # ==================================================

        patterns = [

            r"(?:name)\s*[:\-]\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,3})",

            r"(?:candidate name)\s*[:\-]\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,3})",

            r"(?:student name)\s*[:\-]\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,3})",

        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                text,
                re.IGNORECASE
            )

            if match:

                name = match.group(
                    1
                ).strip()

                return name

        # ==================================================
        # Pattern 2: Email address
        # ==================================================

        email_match = re.search(
            r"\b([A-Za-z0-9._%+-]+)@"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            text
        )

        if email_match:

            username = email_match.group(
                1
            )

            username = re.sub(
                r"[._\-]+",
                " ",
                username
            )

            words = username.split()

            if len(words) >= 2:

                return " ".join(
                    word.capitalize()
                    for word in words
                )

        # ==================================================
        # Pattern 3: First meaningful line
        # ==================================================

        first_page = documents[0].page_content

        lines = [
            line.strip()
            for line in first_page.splitlines()
            if line.strip()
        ]

        # Ignore common headings

        ignored = {
            "resume",
            "curriculum vitae",
            "cv",
            "profile",
            "personal details",
            "education",
            "objective",
            "summary"
        }

        for line in lines[:15]:

            clean_line = line.strip()

            if (
                clean_line.lower()
                in ignored
            ):
                continue

            # Names usually have relatively few words

            words = clean_line.split()

            if (
                2 <= len(words) <= 5
                and
                len(clean_line) <= 60
            ):

                # Avoid obvious sentences

                if not any(
                    char in clean_line
                    for char in ".:,;!?()"
                ):

                    return clean_line

        return None

    # ======================================================
    # LOAD PDF
    # ======================================================

    @staticmethod
    def load_pdf(pdf_path: str):

        loader = PyPDFLoader(
            pdf_path
        )

        documents = loader.load()

        filename = os.path.basename(
            pdf_path
        )

        # --------------------------------------------------
        # Detect document owner
        # --------------------------------------------------

        person_name = (
            PDFLoader._extract_person_name(
                documents
            )
        )

        # --------------------------------------------------
        # Add metadata
        # --------------------------------------------------

        for document in documents:

            # Source filename

            document.metadata[
                "source"
            ] = filename

            # Document owner

            document.metadata[
                "owner"
            ] = (
                person_name
                if person_name
                else "Unknown"
            )

            # Original page number

            if "page" in document.metadata:

                document.metadata[
                    "page"
                ] = (
                    document.metadata["page"]
                    + 1
                )

        print(
            "=" * 60
        )

        print(
            "PDF:",
            filename
        )

        print(
            "Detected Owner:",
            person_name
        )

        print(
            "Pages:",
            len(documents)
        )

        print(
            "=" * 60
        )

        return documents

    # ======================================================
    # LOAD MULTIPLE PDFs
    # ======================================================

    @staticmethod
    def load_multiple_pdfs(
        pdf_paths
    ):

        all_documents = []

        for pdf_path in pdf_paths:

            documents = (
                PDFLoader.load_pdf(
                    pdf_path
                )
            )

            all_documents.extend(
                documents
            )

        return all_documents