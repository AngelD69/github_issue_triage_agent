from triage_agent.chunking import chunk_markdown, slugify_heading, split_by_headings


def test_split_by_headings_groups_text_under_nearest_heading():
    text = "# Title\nIntro text\n## Setup\nStep one\nStep two\n## Usage\nHow to use"
    headings = [h for h, _ in split_by_headings(text)]
    assert headings == ["Title", "Setup", "Usage"]


def test_split_by_headings_keeps_text_before_first_heading():
    text = "preamble\n# Title\nbody"
    sections = split_by_headings(text)
    assert sections[0] == ("", "preamble")
    assert sections[1][0] == "Title"


def test_chunk_markdown_splits_long_sections_with_overlap():
    long_body = "x" * 250
    text = f"# Heading\n{long_body}"
    chunks = chunk_markdown(
        text, file_path="doc.md", base_url="https://example/doc.md", max_chars=100, overlap_chars=20
    )

    assert len(chunks) > 1
    assert all(c.heading == "Heading" for c in chunks)
    assert all(c.file_path == "doc.md" for c in chunks)
    # the tail of one chunk should reappear at the head of the next (the overlap)
    assert chunks[0].text[-20:] in chunks[1].text


def test_chunk_markdown_keeps_short_sections_whole():
    text = "# Heading\nshort body"
    chunks = chunk_markdown(text, file_path="doc.md", base_url="https://example/doc.md")
    assert len(chunks) == 1
    assert chunks[0].text == "# Heading\nshort body"


def test_chunk_markdown_sets_heading_anchor_in_url():
    text = "# My Heading\nsome text"
    chunks = chunk_markdown(text, file_path="doc.md", base_url="https://example/doc.md")
    assert chunks[0].url == "https://example/doc.md#my-heading"


def test_chunk_markdown_uses_base_url_with_no_heading():
    text = "no heading here, just text"
    chunks = chunk_markdown(text, file_path="doc.md", base_url="https://example/doc.md")
    assert chunks[0].url == "https://example/doc.md"


def test_slugify_heading():
    assert slugify_heading("Getting Started!") == "getting-started"
