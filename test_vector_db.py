from loaders.pdf_loader import PDFLoader
from services.vector_db import VectorDB


PDF_PATH = r"C:\Users\GANAVI V C\OneDrive\Desktop\project on RAG\data\GANAVI V C.pdf"

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200


docs = PDFLoader.load_pdf(
    PDF_PATH,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

db = VectorDB.create(docs)

print("=" * 60)
print("Database Created Successfully")
print("Chunk Size    :", CHUNK_SIZE)
print("Chunk Overlap :", CHUNK_OVERLAP)
print("Total Chunks  :", len(docs))
print("=" * 60)