from pathlib import Path
from tempfile import NamedTemporaryFile
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from app.pipeline import ingest_file, answer_question

app = FastAPI(title='Advanced RAG Platform', version='1.0.0')

class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    use_reranker: bool = True

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.post('/documents')
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in {'.pdf', '.docx', '.txt', '.csv'}:
        raise HTTPException(status_code=415, detail='Supported formats: PDF, DOCX, TXT, CSV')
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(await file.read())
            temp_path = Path(temp.name)
        try:
            count = ingest_file(temp_path)
        finally:
            temp_path.unlink(missing_ok=True)
        return {'chunks_added': count}
    except Exception as exc:
        raise HTTPException(status_code=400, detail='Document processing failed') from exc

@app.post('/ask')
def ask(request: AskRequest):
    try:
        answer, docs = answer_question(request.question, request.use_reranker)
        sources = [{'source': d.metadata.get('source', 'unknown'), 'content': d.page_content} for d in docs]
        return {'answer': answer, 'sources': sources}
    except Exception as exc:
        raise HTTPException(status_code=500, detail='Answer generation failed; check server configuration') from exc
