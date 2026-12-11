"""Splits markdown docs into chunks by heading, with a size cap and overlap."""

import re

from triage_agent.schemas import DocChunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_SLUG_STRIP_RE = re.compile(r"[^\w\- ]")


def slugify_heading(heading: str) -> str:
    """Turn a heading into the anchor slug GitHub would give it."""
    slug = _SLUG_STRIP_RE.sub("", heading.lower()).strip()
    return re.sub(r"\s+", "-", slug)


def split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, section_text) pairs along heading lines.

    Text before the first heading is kept under an empty heading ("").
    """
    sections: list[tuple[str, str]] = []
    heading = ""
    lines: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            if lines:
                sections.append((heading, "\n".join(lines).strip()))
            heading = match.group(2).strip()
            lines = [line]
        else:
            lines.append(line)

    if lines:
        sections.append((heading, "\n".join(lines).strip()))

    return [(h, body) for h, body in sections if body]


def _split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        pieces.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap_chars
    return pieces


def chunk_markdown(
    text: str,
    file_path: str,
    base_url: str,
    max_chars: int = 1000,
    overlap_chars: int = 100,
) -> list[DocChunk]:
    """Chunk `text` by heading, capping each piece at `max_chars` with overlap.

    Each chunk's URL is `base_url`, with a `#<heading-slug>` anchor appended
    when the chunk falls under a heading.
    """
    chunks: list[DocChunk] = []

    for heading, section_text in split_by_headings(text):
        url = f"{base_url}#{slugify_heading(heading)}" if heading else base_url
        for piece in _split_with_overlap(section_text, max_chars, overlap_chars):
            chunks.append(DocChunk(text=piece, file_path=file_path, heading=heading, url=url))

    return chunks
