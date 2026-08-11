import re
from collections import defaultdict


class HybridRetriever:

    def __init__(
        self,
        vector_db,
        top_k=3,
        vector_k=10,
        keyword_k=10
    ):
        self.vector_db = vector_db
        self.top_k = top_k
        self.vector_k = vector_k
        self.keyword_k = keyword_k

    # ==========================================================
    # TOKENIZATION
    # ==========================================================

    @staticmethod
    def _tokenize(text):

        text = text.lower()

        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        return set(
            token
            for token in text.split()
            if len(token) > 1
        )

    # ==========================================================
    # KEYWORD SCORE
    # ==========================================================

    def _keyword_score(
        self,
        question,
        document
    ):

        question_tokens = self._tokenize(
            question
        )

        document_tokens = self._tokenize(
            document.page_content
        )

        if not question_tokens:
            return 0.0

        matched = (
            question_tokens
            .intersection(document_tokens)
        )

        return (
            len(matched)
            / len(question_tokens)
        )

    # ==========================================================
    # VECTOR SEARCH
    # ==========================================================

    def _vector_search(self, question):

        try:

            documents = (
                self.vector_db.similarity_search(
                    question,
                    k=self.vector_k
                )
            )

            return documents

        except Exception as e:

            print(
                "Vector search error:",
                e
            )

            return []

    # ==========================================================
    # KEYWORD SEARCH
    # ==========================================================

    def _keyword_search(self, question):

        documents = []

        try:

            data = self.vector_db.get(
                include=[
                    "documents",
                    "metadatas"
                ]
            )

            raw_documents = data.get(
                "documents",
                []
            )

            metadatas = data.get(
                "metadatas",
                []
            )

            for index, content in enumerate(
                raw_documents
            ):

                metadata = {}

                if index < len(metadatas):
                    metadata = (
                        metadatas[index]
                        or {}
                    )

                # Create a lightweight document
                from langchain_core.documents import Document

                document = Document(
                    page_content=content,
                    metadata=metadata
                )

                score = self._keyword_score(
                    question,
                    document
                )

                if score > 0:

                    documents.append(
                        (
                            document,
                            score
                        )
                    )

            documents.sort(
                key=lambda item: item[1],
                reverse=True
            )

            return [
                document
                for document, score
                in documents[:self.keyword_k]
            ]

        except Exception as e:

            print(
                "Keyword search error:",
                e
            )

            return []

    # ==========================================================
    # REMOVE DUPLICATES
    # ==========================================================

    @staticmethod
    def _remove_duplicates(
        documents
    ):

        unique_documents = []

        seen = set()

        for document in documents:

            source = document.metadata.get(
                "source",
                ""
            )

            page = document.metadata.get(
                "page",
                ""
            )

            content = document.page_content

            document_id = (
                source,
                page,
                content
            )

            if document_id not in seen:

                seen.add(
                    document_id
                )

                unique_documents.append(
                    document
                )

        return unique_documents

    # ==========================================================
    # HYBRID SEARCH
    # ==========================================================

    def invoke(self, question):

        print("=" * 60)
        print("HYBRID RETRIEVAL")
        print("=" * 60)

        print(
            "Question:",
            question
        )

        # ------------------------------------------------------
        # VECTOR SEARCH
        # ------------------------------------------------------

        vector_documents = (
            self._vector_search(
                question
            )
        )

        print(
            "Vector results:",
            len(vector_documents)
        )

        # ------------------------------------------------------
        # KEYWORD SEARCH
        # ------------------------------------------------------

        keyword_documents = (
            self._keyword_search(
                question
            )
        )

        print(
            "Keyword results:",
            len(keyword_documents)
        )

        # ------------------------------------------------------
        # COMBINE RESULTS
        # ------------------------------------------------------

        combined_documents = (
            vector_documents
            +
            keyword_documents
        )

        combined_documents = (
            self._remove_duplicates(
                combined_documents
            )
        )

        print(
            "Combined unique results:",
            len(combined_documents)
        )

        # ------------------------------------------------------
        # SCORE EACH DOCUMENT
        # ------------------------------------------------------

        scored_documents = []

        vector_ids = {}

        for index, document in enumerate(
            vector_documents
        ):

            key = (
                document.metadata.get(
                    "source",
                    ""
                ),
                document.metadata.get(
                    "page",
                    ""
                ),
                document.page_content
            )

            vector_ids[key] = index

        for document in combined_documents:

            key = (
                document.metadata.get(
                    "source",
                    ""
                ),
                document.metadata.get(
                    "page",
                    ""
                ),
                document.page_content
            )

            keyword_score = (
                self._keyword_score(
                    question,
                    document
                )
            )

            # --------------------------------------------------
            # Vector rank score
            # --------------------------------------------------

            if key in vector_ids:

                rank = vector_ids[key]

                vector_score = (
                    1.0 / (rank + 1)
                )

            else:

                vector_score = 0.0

            # --------------------------------------------------
            # Hybrid score
            # --------------------------------------------------

            hybrid_score = (
                0.6 * vector_score
                +
                0.4 * keyword_score
            )

            scored_documents.append(
                (
                    document,
                    hybrid_score,
                    vector_score,
                    keyword_score
                )
            )

        # ------------------------------------------------------
        # SORT BY HYBRID SCORE
        # ------------------------------------------------------

        scored_documents.sort(
            key=lambda item: item[1],
            reverse=True
        )

        # ------------------------------------------------------
        # DISPLAY SCORES
        # ------------------------------------------------------

        for index, (
            document,
            hybrid_score,
            vector_score,
            keyword_score
        ) in enumerate(
            scored_documents[:self.top_k],
            start=1
        ):

            print(
                f"{index}. "
                f"Hybrid={hybrid_score:.3f} "
                f"Vector={vector_score:.3f} "
                f"Keyword={keyword_score:.3f} "
                f"Source="
                f"{document.metadata.get('source', 'Unknown')}"
            )

        # ------------------------------------------------------
        # FINAL TOP K
        # ------------------------------------------------------

        return [
            document
            for document, score, vector, keyword
            in scored_documents[:self.top_k]
        ]