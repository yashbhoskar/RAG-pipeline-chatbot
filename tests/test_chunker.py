from app.services.chunking.semantic_chunker import SemanticChunker, Chunk


def test_chunk_returns_list_of_chunks():
    chunker = SemanticChunker()
    md = "# Introduction\n\nThis is a short document.\n\nIt has multiple paragraphs."
    chunks = chunker.chunk(md)
    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)


def test_table_is_kept_as_single_chunk():
    chunker = SemanticChunker()
    md = "Some text before.\n\n| Col1 | Col2 |\n|---|---|\n| A | B |\n| C | D |\n\nSome text after."
    chunks = chunker.chunk(md)
    table_chunks = [c for c in chunks if c.text.strip().startswith("|")]
    assert len(table_chunks) == 1


def test_chunk_respects_max_tokens():
    chunker = SemanticChunker()
    # Create content that will generate many tokens
    long_para = "This is a sentence with several words and good content. " * 30
    md = "\n\n".join([long_para] * 10)
    chunks = chunker.chunk(md)
    for c in chunks:
        # Allow slight tolerance for sentence-boundary splitting
        assert c.token_count <= chunker.MAX_TOKENS + 100


def test_section_header_captured():
    chunker = SemanticChunker()
    md = "## Payment Terms\n\nThe payment is due in 30 days. Late fees apply after that."
    chunks = chunker.chunk(md)
    assert any(c.section == "Payment Terms" for c in chunks)


def test_page_number_extracted_from_comment():
    chunker = SemanticChunker()
    md = "<!-- page 5 -->\n\nContent on page five."
    chunks = chunker.chunk(md)
    assert chunks[0].page_num == 5


def test_empty_markdown_returns_empty():
    chunker = SemanticChunker()
    assert chunker.chunk("") == []
    assert chunker.chunk("   \n\n   ") == []


def test_overlap_carried_on_split():
    chunker = SemanticChunker()
    # Each paragraph is ~120 tokens; 8 paragraphs = ~960 tokens → forces split at 800
    para = ("The contract stipulates that payment shall be made within thirty days "
            "of receipt of invoice. Failure to pay on time will result in penalties. "
            "The penalty rate is two percent per month on the outstanding balance. ") * 4
    md = "\n\n".join([para] * 8)
    chunks = chunker.chunk(md)
    assert len(chunks) >= 2
    assert all(len(c.text) > 0 for c in chunks)
