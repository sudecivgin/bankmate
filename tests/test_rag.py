from bankmate.rag.ingest import load_docs, split_markdown


def test_chunks_are_section_aware():
    chunks = split_markdown("demo", "---\ntitle: Demo Doc\n---\n> disclaimer\n\n## A\nmetin a\n\n## B\nmetin b\n")
    assert [c.section for c in chunks] == ["A", "B"]
    assert chunks[0].source == "Demo Doc › A"
    assert all("disclaimer" not in c.content for c in chunks)


def test_all_docs_load():
    chunks = load_docs("data/docs")
    assert len(chunks) >= 15
    assert len({c.id for c in chunks}) == len(chunks)


def test_retrieval_finds_relevant_section(retriever):
    hits = retriever.retrieve("Kartımı kaybettim ne yapmalıyım")
    assert hits and hits[0].chunk.section.startswith("Kartımı kaybettim")


def test_irrelevant_query_returns_nothing(retriever):
    assert retriever.retrieve("zzzz qqqq xxxx") == []
