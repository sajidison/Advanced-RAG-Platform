from pathlib import Path
from pypdf import PdfReader
from docx import Document


def load_document(file_path: str) -> str:
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".txt":
        return path.read_text(encoding="utf-8")

    elif extension == ".docx":
        document = Document(file_path)
        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    elif extension == ".csv":
        import pandas as pd
        df = pd.read_csv(file_path)
        return df.to_string(index=False)

    else:
        raise ValueError(f"Unsupported file format: {extension}")
