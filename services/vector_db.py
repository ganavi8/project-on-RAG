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

        # --------------------------------------------------
        # Split documents into chunks
        # --------------------------------------------------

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
        # Create embeddings
        # --------------------------------------------------

        embeddings = get_embedding()

        # --------------------------------------------------
        # Create Chroma vector database
        # --------------------------------------------------

        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        print(
            "Vector Database Created Successfully"
        )

        return db