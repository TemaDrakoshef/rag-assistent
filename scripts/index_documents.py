from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ai.embeddings import embed, get_embeddings
from app.config import BASE_DIR
from app.models.session import SessionLocal
from app.repositories.chunks import add_chunks


def main() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    texts = [path.read_text(encoding="utf-8") for path in paths]

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        get_embeddings().tokenizer,
        chunk_size=400,
        chunk_overlap=60,
    )

    chunks = []
    for text in texts:
        chunks.extend(splitter.split_text(text))

    vectors = embed(chunks)

    with SessionLocal.begin() as db:
        add_chunks(db, chunks, vectors)

    print(f"Проиндексировано документов: {len(paths)}")


if __name__ == "__main__":
    main()
