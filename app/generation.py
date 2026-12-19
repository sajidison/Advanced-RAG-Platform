import requests
from app.config import settings

def generate_answer(question: str, documents: list) -> str:
    if not documents:
        return 'I could not find relevant information in the indexed documents.'
    context = '\n\n'.join(f'[Source {i+1}] {doc.page_content}' for i, doc in enumerate(documents))
    prompt = ('Answer the question using only the context below. If the answer is not present, say so. '
              'Cite supporting source numbers.\n\nCONTEXT:\n' + context + '\n\nQUESTION:\n' + question)
    response = requests.post(
        f'{settings.ollama_base_url.rstrip("/")}/api/generate',
        json={'model': settings.ollama_model, 'prompt': prompt, 'stream': False},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()['response'].strip()
