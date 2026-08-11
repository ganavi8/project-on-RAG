from langchain.chains.combine_documents import create_stuff_documents_chain

from prompts.prompt import RAG_PROMPT
from services.llm import LLM
from services.hybrid_retriever import HybridRetriever
from services.reranker import Reranker


# ==========================================================
# LEVEL 3 RAG SERVICE
# Hybrid Retrieval + Reranking + LLM
# ==========================================================


class RAGService:

    @staticmethod
    def create_chain(
        vector_db,
        top_k=3,
        vector_k=10,
        keyword_k=10
    ):

        # ==================================================
        # HYBRID RETRIEVER
        # ==================================================

        hybrid_retriever = HybridRetriever(
            vector_db=vector_db,
            top_k=top_k,
            vector_k=vector_k,
            keyword_k=keyword_k
        )

        # ==================================================
        # RERANKER
        # ==================================================

        reranker = Reranker(
            top_k=top_k
        )

        # ==================================================
        # DOCUMENT CHAIN
        # ==================================================

        document_chain = (
            create_stuff_documents_chain(
                llm=LLM.load(),
                prompt=RAG_PROMPT
            )
        )

        # ==================================================
        # CUSTOM LEVEL 3 RETRIEVAL CHAIN
        # ==================================================

        class CustomRetrievalChain:

            def invoke(self, inputs):

                question = inputs["input"]

                conversation_history = (
                    inputs.get(
                        "conversation_history",
                        ""
                    )
                )

                print("=" * 70)
                print("LEVEL 3 RAG PIPELINE")
                print("=" * 70)

                print(
                    "Question:",
                    question
                )

                # ==================================================
                # STEP 1 - HYBRID RETRIEVAL
                # ==================================================

                print()
                print(
                    "STEP 1: HYBRID RETRIEVAL"
                )

                candidate_documents = (
                    hybrid_retriever.invoke(
                        question
                    )
                )

                print(
                    "Hybrid candidates:",
                    len(candidate_documents)
                )

                # ==================================================
                # STEP 2 - RERANKING
                # ==================================================

                print()
                print(
                    "STEP 2: RERANKING"
                )

                documents = (
                    reranker.rerank(
                        question,
                        candidate_documents
                    )
                )

                print(
                    "Final documents:",
                    len(documents)
                )

                # ==================================================
                # STEP 3 - BUILD LLM INPUT
                # ==================================================

                if conversation_history:

                    llm_input = f"""
Previous conversation:

{conversation_history}

Current question:

{question}

Use the previous conversation only to understand
references such as "her", "his", "their", "that",
"the same person", or follow-up questions.

Answer the current question using only the
retrieved document evidence.

Do not invent information.
"""

                else:

                    llm_input = question

                # ==================================================
                # STEP 4 - LLM GENERATION
                # ==================================================

                print()
                print(
                    "STEP 3: LLM GENERATION"
                )

                answer = document_chain.invoke(
                    {
                        "input": llm_input,
                        "context": documents
                    }
                )

                # ==================================================
                # FINAL RESULT
                # ==================================================

                print()
                print(
                    "RAG ANSWER GENERATED"
                )

                print("=" * 70)

                return {
                    "input": question,
                    "context": documents,
                    "answer": answer
                }

        return CustomRetrievalChain()