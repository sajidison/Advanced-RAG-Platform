from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings

def split_text(text: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[str]:
    if not text or not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=settings.chunk_overlap if chunk_overlap is None else chunk_overlap,
        separators=['\n\n', '\n', '. ', ' ', ''],
    )
    return splitter.split_text(text)
