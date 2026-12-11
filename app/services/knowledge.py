from sqlalchemy.orm import Session

from app.ai.embeddings import embed
from app.repositories.chunks import search_chunks


def search(db: Session, question: str, top_k: int = 3):
    vector = embed([question])[0]
    return search_chunks(db, vector, top_k)


def get_context(db: Session, question: str, top_k: int = 3):
    chunks = search(db, question, top_k=top_k)
    print(chunks)
    return [{"id": id, "content": content} for id, content, _ in chunks]
