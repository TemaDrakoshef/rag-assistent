import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

MAX_SEQ_LENGTH = 512
BASE_DIR = Path(__file__).resolve().parent

DATABASE_URL = os.environ["DATABASE_URL"]


model = SentenceTransformer(
    "BAAI/bge-m3",
    device="cuda",
    model_kwargs={"torch_dtype": "float16"},
)
model.max_seq_length = MAX_SEQ_LENGTH
DIMENSIONS = model.get_embedding_dimension()


def init_database():
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding VECTOR({DIMENSIONS}) NOT NULL
            );
            """
        )
        register_vector(conn)
        conn.commit()


def index_documents(files_pattern="*.md", batch_size=8) -> list[tuple[str, Vector]]:
    paths = (BASE_DIR / "data" / "docs").glob(files_pattern)
    doc_texts = [path.read_text(encoding="utf-8") for path in paths]

    document_vectors = model.encode(
        doc_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
    )
    return zip(doc_texts, document_vectors)


def write_chunks_to_db(chunks: list[tuple[str, Vector]]):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        for text, vector in chunks:
            conn.execute(
                "INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
                (text, Vector(vector)),
            )
        conn.commit()


def search(question: str, top_k=3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(model.encode([question], normalize_embeddings=True)[0])

        return conn.execute(
            """
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s;
            """,
            (question_vector, top_k),
        ).fetchall()


def main():
    init_database()

    if "--index" in sys.argv:
        chunks = index_documents()
        write_chunks_to_db(chunks)
        print("Документы проиндексированы")
        return

    while True:
        question = input("Введите вопрос: ")
        for id, content, distance in search(question):
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("---------------------")


if __name__ == "__main__":
    main()
