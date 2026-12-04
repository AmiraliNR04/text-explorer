"""Split text into meaningful chunks for RAG."""

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    index: int
    start: int
    end: int


def split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p for p in parts if p.strip()]


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r'\n\s*\n', text)
    return [p.strip() for p in parts if p.strip()]


def _word_aware_suffix(text: str, max_chars: int) -> tuple[str, int]:
    """Return (suffix, offset_from_start) cut at a word boundary."""
    if len(text) <= max_chars:
        return text, 0
    window = text[-2 * max_chars:] if len(text) > 2 * max_chars else text
    base_offset = len(text) - len(window)
    target = len(window) - max_chars
    space = window.find(" ", target)
    if space == -1:
        space = target
    return window[space + 1:], base_offset + space + 1


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be > overlap")
    if not text or not text.strip():
        return []

    chunks = []
    paragraphs = split_paragraphs(text)
    current = ""
    current_start = 0
    pos = 0

    for para in paragraphs:
        para_start = text.find(para, pos)
        pos = para_start + len(para)

        if len(para) > chunk_size:
            if current:
                chunks.append(Chunk(current.strip(), len(chunks),
                                    current_start, current_start + len(current.strip())))
                current = ""
            for sent in split_sentences(para):
                if len(current) + len(sent) + 1 <= chunk_size:
                    if not current:
                        current_start = para_start
                    current += sent + " "
                else:
                    if current:
                        chunks.append(Chunk(current.strip(), len(chunks),
                                            current_start, current_start + len(current.strip())))
                        tail, tail_off = _word_aware_suffix(current, overlap)
                        current = tail + sent + " "
                        current_start = current_start + tail_off
                    else:
                        for i in range(0, len(sent), chunk_size - overlap):
                            piece = sent[i:i + chunk_size]
                            chunks.append(Chunk(piece.strip(), len(chunks),
                                                para_start + i, para_start + i + len(piece.strip())))
            continue

        if len(current) + len(para) + 2 <= chunk_size:
            if not current:
                current_start = para_start
            current += para + "\n\n"
        else:
            if current:
                chunks.append(Chunk(current.strip(), len(chunks),
                                    current_start, current_start + len(current.strip())))
                tail, tail_off = _word_aware_suffix(current, overlap)
                current = tail + para + "\n\n"
                current_start = current_start + tail_off
            else:
                current = para + "\n\n"
                current_start = para_start

    if current.strip():
        chunks.append(Chunk(current.strip(), len(chunks),
                            current_start, current_start + len(current.strip())))

    return chunks