import re


class Reranker:

    def __init__(self, top_k=3):
        self.top_k = top_k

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

        return set(
            word
            for word in text.split()
            if word not in stop_words
            and len(word) > 1
        )

    # ==========================================================
    # KEYWORD RELEVANCE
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
            .intersection(
                document_tokens
            )
        )

        return (
            len(matched)
            /
            len(question_tokens)
        )

    # ==========================================================
    # ENTITY / SOURCE RELEVANCE
    # ==========================================================

    def _source_score(
        self,
        question,
        document
    ):

        question_tokens = self._tokenize(
            question
        )

        owner = document.metadata.get(
            "owner",
            ""
        )

        source = document.metadata.get(
            "source",
            ""
        )

        source_text = (
            f"{owner} {source}"
        )

        source_tokens = self._tokenize(
            source_text
        )

        if not question_tokens:
            return 0.0

        matched = (
            question_tokens
            .intersection(
                source_tokens
            )
        )

        return (
            len(matched)
            /
            len(question_tokens)
        )

    # ==========================================================
    # RERANK
    # ==========================================================

    def rerank(
        self,
        question,
        documents
    ):

        print("=" * 60)
        print("RERANKING")
        print("=" * 60)

        print(
            "Input documents:",
            len(documents)
        )

        scored_documents = []

        for index, document in enumerate(
            documents
        ):

            keyword_score = (
                self._keyword_score(
                    question,
                    document
                )
            )

            source_score = (
                self._source_score(
                    question,
                    document
                )
            )

            # Original rank contribution
            rank_score = (
                1.0 / (index + 1)
            )

            # Combined reranking score
            rerank_score = (
                0.50 * keyword_score
                +
                0.30 * source_score
                +
                0.20 * rank_score
            )

            scored_documents.append(
                (
                    document,
                    rerank_score,
                    keyword_score,
                    source_score
                )
            )

        # ======================================================
        # SORT
        # ======================================================

        scored_documents.sort(
            key=lambda item: item[1],
            reverse=True
        )

        # ======================================================
        # DISPLAY
        # ======================================================

        print(
            "Reranked results:"
        )

        for index, (
            document,
            rerank_score,
            keyword_score,
            source_score
        ) in enumerate(
            scored_documents[:self.top_k],
            start=1
        ):

            print(
                f"{index}. "
                f"Rerank={rerank_score:.3f} "
                f"Keyword={keyword_score:.3f} "
                f"Source={source_score:.3f} "
                f"Source="
                f"{document.metadata.get('source', 'Unknown')}"
            )

        print(
            "Final documents:",
            min(
                self.top_k,
                len(scored_documents)
            )
        )

        return [
            document
            for document,
            score,
            keyword,
            source
            in scored_documents[:self.top_k]
        ]