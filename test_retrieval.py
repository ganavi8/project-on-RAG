from services.vector_db import VectorDB

db = VectorDB.load()

question = "What is Ganavi's CGPA?"

docs = db.similarity_search(
    question,
    k=3
)

print("\n" + "=" * 70)
print("RETRIEVED DOCUMENTS")
print("=" * 70)

for i, doc in enumerate(docs, 1):

    print(f"\n--- RESULT {i} ---")

    print("SOURCE:", doc.metadata.get("source"))
    print("PAGE:", doc.metadata.get("page"))

    print("\nCONTENT:")
    print(doc.page_content)

    print("-" * 70)