from app.chunking import split_text

def test_empty_text_returns_no_chunks():
    assert split_text('') == []
    assert split_text('   ') == []

def test_text_is_split():
    chunks = split_text('A sentence. ' * 100, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(chunks)
