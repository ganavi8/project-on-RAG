from services.embedding import get_embedding

embedding = get_embedding()

vector = embedding.embed_query("What is Artificial Intelligence?")

print("Embedding generated successfully!")
print("Vector length:", len(vector))