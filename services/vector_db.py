from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.embedding import get_embedding


class VectorDB:

    @staticmethod
    def create(
        documents,
        chunk_size=500,
        chunk_overlap=50
    ):

        print("=" * 60)
        print("Creating Vector Database")
        print("=" * 60)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

        chunks = splitter.split_documents(
            documents
        )

        print(
            "Original Documents:",
            len(documents)
        )

        print(
            "Chunks Created:",
            len(chunks)
        )

        print(
            "Chunk Size:",
            chunk_size
        )

        print(
            "Chunk Overlap:",
            chunk_overlap
        )

        # --------------------------------------------------
        # Ensure metadata exists
        # --------------------------------------------------

        for chunk in chunks:

            if "source" not in chunk.metadata:

                chunk.metadata["source"] = (
                    "Unknown PDF"
                )

            if "page" not in chunk.metadata:

                chunk.metadata["page"] = (
                    "Unknown"
                )

        # --------------------------------------------------
        # Embeddings
        # --------------------------------------------------

        embeddings = get_embedding()

        # --------------------------------------------------
        # Chroma
        # --------------------------------------------------

        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        print(
            "Vector Database Created Successfully"
        )

        # --------------------------------------------------
        # Debug metadata
        # --------------------------------------------------

        print("=" * 60)
        print("Sample Chunk Metadata")
        print("=" * 60)

        for i, chunk in enumerate(
            chunks[:5],
            start=1
        ):

            print(
                f"Chunk {i}: "
                f"{chunk.metadata}"
            )

        print("=" * 60)

        return db