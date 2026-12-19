from app.chunking import split_text


def test_split_text_returns_chunks():

    text = "This is a test. " * 500

    chunks = split_text(text)

    assert len(chunks) > 1
    assert all(isinstance(chunk, str) for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)
