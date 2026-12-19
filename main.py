import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.pipeline import ingest_file, ask_question


app = FastAPI(
    title="Advanced RAG Platform",
    description="Hybrid RAG with semantic search, BM25 and RRF",
    version="1.0.0"
)

UPLOAD_DIR = Path("data/documents")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class QueryRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Advanced RAG Platform API is running"}


@app.post("/ingest")
async def upload_document(file: UploadFile = File(...)):

    allowed = [".pdf", ".txt", ".docx", ".csv"]

    extension = Path(file.filename).suffix.lower()

    if extension not in allowed:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format"
        )

    destination = UPLOAD_DIR / Path(file.filename).name

    try:
        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = ingest_file(str(destination))
        return result

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/ask")
def ask(request: QueryRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        return ask_question(request.question)

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
