import ollama

from app.config import settings


def generate_answer(query: str, contexts: list[dict]):

    context_text = "\n\n".join(
        f"[Source {i + 1}]\n{item['text']}"
        for i, item in enumerate(contexts)
    )

    prompt = f"""
You are an assistant answering questions using retrieved documents.

Rules:
- Answer using the supplied context.
- Do not invent facts.
- If the answer is unavailable, say so.
- Include source references such as [Source 1].

Context:
{context_text}

Question:
{query}

Answer:
"""

    response = ollama.chat(
        model=settings.OLLAMA_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]
