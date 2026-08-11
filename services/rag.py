import re

from langchain.chains.combine_documents import create_stuff_documents_chain

from prompts.prompt import RAG_PROMPT
from services.llm import LLM


class PersonAwareRetriever:

    def __init__(self, vector_db, top_k=3):

        self.vector_db = vector_db
        self.top_k = top_k

        # Discover all PDF sources dynamically
        self.document_sources = self._discover_sources()

    # ==========================================================
    # DISCOVER DOCUMENT SOURCES
    # ==========================================================

    def _discover_sources(self):

        sources = set()

        try:

            data = self.vector_db.get(
                include=["metadatas"]
            )

            metadatas = data.get(
                "metadatas",
                []
            )

            for metadata in metadatas:

                if not metadata:
                    continue

                source = metadata.get("source")

                if source:
                    sources.add(source)

        except Exception as e:

            print(
                "Source discovery error:",
                e
            )

        return sorted(sources)

    # ==========================================================
    # CONVERT SOURCE NAME TO TOKENS
    # ==========================================================

    @staticmethod
    def _source_tokens(source):

        name = re.sub(
            r"\.pdf$",
            "",
            source,
            flags=re.IGNORECASE
        )

        name = re.sub(
            r"[_\-().]+",
            " ",
            name
        )

        tokens = name.lower().split()

        stop_words = {
            "resume",
            "cv",
            "document",
            "report",
            "file",
            "pdf"
        }

        return [
            token
            for token in tokens
            if token not in stop_words
        ]

    # ==========================================================
    # QUESTION TOKENS
    # ==========================================================

    @staticmethod
    def _question_tokens(question):

        question = question.lower()

        question = re.sub(
            r"[^a-z0-9\s]",
            " ",
            question
        )

        words = question.split()

        stop_words = {
            "what",
            "is",
            "are",
            "the",
            "a",
            "an",
            "of",
            "for",
            "to",
            "and",
            "or",
            "in",
            "on",
            "about",
            "compare",
            "comparison",
            "between",
            "against",
            "tell",
            "me",
            "give",
            "show",
            "does",
            "do",
            "did",
            "has",
            "have",
            "with",
            "their",
            "his",
            "her",
            "how",
            "which",
            "who"
        }

        return [
            word
            for word in words
            if word not in stop_words
        ]

    # ==========================================================
    # DETECT SOURCES MENTIONED IN QUESTION
    # ==========================================================

    def _detect_sources(self, question):

        question_tokens = self._question_tokens(
            question
        )

        matched_sources = []

        for source in self.document_sources:

            source_tokens = self._source_tokens(
                source
            )

            overlap = set(
                question_tokens
            ).intersection(
                set(source_tokens)
            )

            if overlap:

                matched_sources.append(
                    (
                        source,
                        len(overlap)
                    )
                )

        matched_sources.sort(
            key=lambda x: x[1],
            reverse=True
        )

        return [
            source
            for source, score
            in matched_sources
        ]

    # ==========================================================
    # DETECT COMPARISON QUESTION
    # ==========================================================

    @staticmethod
    def _is_comparison_question(question):

        question_lower = question.lower()

        comparison_words = [
            "compare",
            "comparison",
            "between",
            "difference",
            "differences",
            "versus",
            "vs",
            "against"
        ]

        return any(
            word in question_lower
            for word in comparison_words
        )

    # ==========================================================
    # RETRIEVE FROM SPECIFIC SOURCE
    # ==========================================================

    def _retrieve_from_source(
        self,
        question,
        source,
        k=None
    ):

        if k is None:
            k = self.top_k

        candidate_k = max(
            k * 5,
            15
        )

        # ------------------------------------------------------
        # Try metadata filtering
        # ------------------------------------------------------

        try:

            documents = (
                self.vector_db.similarity_search(
                    question,
                    k=candidate_k,
                    filter={
                        "source": source
                    }
                )
            )

            if documents:

                return documents[:k]

        except Exception as e:

            print(
                "Filtered retrieval error:",
                e
            )

        # ------------------------------------------------------
        # Fallback retrieval
        # ------------------------------------------------------

        try:

            documents = (
                self.vector_db.similarity_search(
                    question,
                    k=candidate_k
                )
            )

            filtered_documents = []

            for document in documents:

                document_source = (
                    document.metadata.get(
                        "source",
                        ""
                    )
                )

                if document_source == source:

                    filtered_documents.append(
                        document
                    )

            return filtered_documents[:k]

        except Exception as e:

            print(
                "Fallback retrieval error:",
                e
            )

            return []

    # ==========================================================
    # REMOVE DUPLICATES
    # ==========================================================

    @staticmethod
    def _remove_duplicates(documents):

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
    # MAIN RETRIEVAL
    # ==========================================================

    def invoke(self, question):

        print("=" * 60)
        print("RAG RETRIEVAL")
        print("=" * 60)

        print(
            "Question:",
            question
        )

        matched_sources = self._detect_sources(
            question
        )

        print(
            "Matched Sources:",
            matched_sources
        )

        # ======================================================
        # CASE 1: COMPARISON QUESTION
        # ======================================================

        if (
            self._is_comparison_question(question)
            and len(self.document_sources) >= 2
        ):

            print(
                "Mode: MULTI-DOCUMENT COMPARISON"
            )

            comparison_documents = []

            # Retrieve from EVERY available PDF.
            #
            # This is intentional. A comparison question such
            # as "Compare Ganavi and Sachin" must not depend
            # entirely on filename matching.

            for source in self.document_sources:

                documents = (
                    self._retrieve_from_source(
                        question,
                        source,
                        k=max(self.top_k, 2)
                    )
                )

                print(
                    f"{source}: "
                    f"{len(documents)} chunks"
                )

                comparison_documents.extend(
                    documents
                )

            comparison_documents = (
                self._remove_duplicates(
                    comparison_documents
                )
            )

            print(
                "Final comparison chunks:",
                len(comparison_documents)
            )

            for document in comparison_documents:

                print(
                    "-",
                    document.metadata.get(
                        "source",
                        "Unknown"
                    ),
                    "Page",
                    document.metadata.get(
                        "page",
                        "Unknown"
                    )
                )

            return comparison_documents

        # ======================================================
        # CASE 2: QUESTION MATCHES A SPECIFIC PDF
        # ======================================================

        if matched_sources:

            print(
                "Mode: SOURCE-SPECIFIC RETRIEVAL"
            )

            all_documents = []

            for source in matched_sources:

                documents = (
                    self._retrieve_from_source(
                        question,
                        source,
                        k=self.top_k
                    )
                )

                all_documents.extend(
                    documents
                )

            all_documents = (
                self._remove_duplicates(
                    all_documents
                )
            )

            # Keep the original top-k behavior for normal
            # single-document questions.

            return all_documents[:self.top_k]

        # ======================================================
        # CASE 3: NO PERSON / SOURCE MATCH
        # ======================================================

        print(
            "Mode: NORMAL SEMANTIC RETRIEVAL"
        )

        try:

            documents = (
                self.vector_db.similarity_search(
                    question,
                    k=self.top_k
                )
            )

            return documents

        except Exception as e:

            print(
                "Semantic retrieval error:",
                e
            )

            return []


# ==============================================================
# RAG SERVICE
# ==============================================================

class RAGService:

    @staticmethod
    def create_chain(
        vector_db,
        top_k=3
    ):

        retriever = PersonAwareRetriever(
            vector_db,
            top_k
        )

        # ------------------------------------------------------
        # Create document answering chain
        # ------------------------------------------------------

        document_chain = (
            create_stuff_documents_chain(
                llm=LLM.load(),
                prompt=RAG_PROMPT
            )
        )

        # ------------------------------------------------------
        # Custom retrieval chain
        # ------------------------------------------------------

        class CustomRetrievalChain:

            def invoke(self, inputs):

                question = inputs["input"]

                # ----------------------------------------------
                # Retrieve relevant documents
                # ----------------------------------------------

                documents = retriever.invoke(
                    question
                )

                print(
                    "Documents sent to LLM:",
                    len(documents)
                )

                # ----------------------------------------------
                # Generate grounded answer
                # ----------------------------------------------

                answer = document_chain.invoke(
                    {
                        "input": question,
                        "context": documents
                    }
                )

                # ----------------------------------------------
                # Return LangChain-compatible response
                # ----------------------------------------------

                return {
                    "input": question,
                    "context": documents,
                    "answer": answer
                }

        return CustomRetrievalChain()