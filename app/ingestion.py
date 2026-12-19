from pathlib import Path
import csv
from pypdf import PdfReader
from docx import Document

SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.csv'}

def load_document(path: str | Path) -> str:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f'Unsupported file type: {suffix}')
    if suffix == '.pdf':
        return '\n'.join(page.extract_text() or '' for page in PdfReader(str(file_path)).pages)
    if suffix == '.docx':
        doc = Document(str(file_path))
        return '\n'.join(p.text for p in doc.paragraphs if p.text.strip())
    if suffix == '.csv':
        with file_path.open(encoding='utf-8-sig', newline='') as stream:
            return '\n'.join(' | '.join(row) for row in csv.reader(stream))
    return file_path.read_text(encoding='utf-8')
