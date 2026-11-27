"""Structure-aware chunking.

Policies are written in sections, and a section is usually the natural unit
of meaning ("Carry Forward", "Per Diem"). We therefore:

1. split on Markdown headings and keep the heading path as ``section``;
2. only window long sections (sentence-aligned, with overlap);
3. prepend a *contextual header* (title, section, version, region) to the
   text that gets embedded/indexed, so a chunk like "may carry forward a
   maximum of 10 days" is still findable by "leave policy".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from policy_rag.models import Chunk, DocumentMetadata
from policy_rag.text import split_sentences

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Section:
    path: str
    text: str


def split_sections(body: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            # Drop the H1 document title from the path; it's in the header anyway.
            names = [name for level, name in stack if level > 1] or [n for _, n in stack]
            sections.append(Section(" > ".join(names) or "Overview", text))
        buf.clear()

    for line in body.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            level, name = len(m.group(1)), m.group(2).strip()
            stack = [(lv, n) for lv, n in stack if lv < level]
            stack.append((level, name))
        else:
            buf.append(line)
    flush()
    return sections


def window_sentences(text: str, max_words: int, overlap_words: int) -> list[str]:
    sentences = split_sentences(text)
    if sum(len(s.split()) for s in sentences) <= max_words:
        return [" ".join(sentences)] if sentences else []

    windows: list[str] = []
    current: list[str] = []
    count = 0
    for sent in sentences:
        n = len(sent.split())
        if current and count + n > max_words:
            windows.append(" ".join(current))
            # carry trailing sentences forward as overlap
            carry: list[str] = []
            carried = 0
            for s in reversed(current):
                if carried + len(s.split()) > overlap_words:
                    break
                carry.insert(0, s)
                carried += len(s.split())
            current, count = carry, carried
        current.append(sent)
        count += n
    if current:
        windows.append(" ".join(current))
    return windows


def contextual_header(meta: DocumentMetadata, section: str) -> str:
    region = "Global" if meta.region == "global" else f"Region {meta.region}"
    tags = f" | Tags: {', '.join(meta.tags)}" if meta.tags else ""
    return f"{meta.title} ({meta.doc_id} v{meta.version}, {region}) | {section}{tags}"


def chunk_document(meta: DocumentMetadata, body: str, max_words: int = 160, overlap_words: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    position = 0
    for section in split_sections(body):
        for piece in window_sentences(section.text, max_words, overlap_words):
            header = contextual_header(meta, section.path)
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.key}#{position}",
                    doc_key=meta.key,
                    section=section.path,
                    position=position,
                    text=piece,
                    embed_text=f"{header}\n{piece}",
                )
            )
            position += 1
    return chunks
