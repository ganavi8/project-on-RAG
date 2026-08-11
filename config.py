from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL_NAME = "llama-3.1-8b-instant"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

DB_DIRECTORY = "chroma_db"