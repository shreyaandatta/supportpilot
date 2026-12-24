"""Turn an uploaded PDF or Markdown file into chunks."""

import io
import re
import time
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from itertools import islice
from pathlib import PurePosixPath
from threading import Lock

from app.config import ROOT, get_settings
from app.db import Chunk

MAX_TOKENS = 450  # heading + text; the model truncates at 512
OVERLAP_TOKENS = 50
MAX_HEADING_CHARS = 200
PDF_SECONDS = 60  # a small file can hold hours of drawing operations
EXTENSIONS = {".pdf", ".md", ".markdown"}

TokenCounter = Callable[[str], int]

# Tried in order on a block that is too long: lines, sentences, words.
_SPLITS = (("\n", r"\n"), (" ", r"(?<=[.!?\u0964])\s+"), (" ", r"\s+"))

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_ATX = re.compile(r"^ {0,3}(#{1,6})(?:\s+(.*))?$")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)\s*$")
_LIST_OR_QUOTE = re.compile(r"^\s*([-*+>]|\d+[.)])\s")


class IngestError(ValueError):
    """The file cannot be used; the message is safe to show to the uploader."""


_tokenizer_lock = Lock()  # uploads run in threads; the tokenizer is not thread safe


@lru_cache
def _tokenizer():
    from transformers import AutoTokenizer

    name = get_settings().embedding_model
    local = ROOT / name
    return AutoTokenizer.from_pretrained(
        str(local) if local.is_dir() else name,
        cache_dir=str(ROOT / "models"),
        local_files_only=True,
    )


def count_model_tokens(text: str) -> int:
    with _tokenizer_lock:
        return len(_tokenizer().encode(text, add_special_tokens=False, verbose=False))


def file_extension(filename: str) -> str:
    extension = PurePosixPath(filename.lower()).suffix
    if extension not in EXTENSIONS:
        raise IngestError("Only PDF (.pdf) and Markdown (.md) files are supported.")
    return extension


def ingest(filename: str, data: bytes, count: TokenCounter = count_model_tokens) -> list[Chunk]:
    """Extract and chunk a file. Raises IngestError if there is nothing usable."""
    extension = file_extension(filename)
    if not data:
        raise IngestError("The file is empty.")
    sections = _pdf_sections(data) if extension == ".pdf" else _markdown_sections(data)
    limit = get_settings().max_chunks
    found = (
        chunk
        for heading, page, blocks in sections
        for chunk in _chunk_section(heading, page, blocks, count)
    )
    chunks = list(islice(found, limit + 1))
    if not chunks:
        raise IngestError("The file has no text to index.")
    if len(chunks) > limit:
        raise IngestError(f"The file is too long: it needs more than {limit} sections.")
    return chunks


def _check_length(chars: int) -> None:
    limit = get_settings().max_document_chars
    if chars > limit:
        raise IngestError(f"The file has too much text. The limit is {limit:,} characters.")


Section = tuple[str | None, int | None, list[str]]  # heading, page, paragraphs


def _pdf_sections(data: bytes) -> list[Section]:
    """One section per page, so every chunk has an exact page number."""
    from pypdf import PdfReader

    if b"%PDF-" not in data[:1024]:
        raise IngestError("The file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError("The PDF is password protected.")
        max_pages = get_settings().max_pdf_pages
        if len(reader.pages) > max_pages:
            raise IngestError(f"The PDF has too many pages. The limit is {max_pages}.")
        pages, chars = [], 0
        deadline = time.monotonic() + PDF_SECONDS

        def check_time(*args) -> None:  # called for every drawing operation
            if time.monotonic() > deadline:
                raise IngestError("The PDF is too complex to read.")

        for page in reader.pages:
            check_time()
            pages.append(page.extract_text(visitor_operand_before=check_time) or "")
            chars += len(pages[-1])
            _check_length(chars)
    except IngestError:
        raise
    except Exception as e:  # pypdf raises many types on damaged files
        raise IngestError("The PDF could not be read. It may be damaged or encrypted.") from e

    # Digits alone are usually just page numbers on a scanned page.
    if not any(ch.isalpha() for page in pages for ch in page):
        raise IngestError(
            "The PDF has no extractable text. Scanned or image-only PDFs are not supported."
        )
    return [(None, n, _paragraphs(text)) for n, text in enumerate(pages, start=1)]


def _paragraphs(text: str) -> list[str]:
    return [p.strip("\n") for p in re.split(r"\n\s*\n", text) if p.strip()]


def _markdown_sections(data: bytes) -> list[Section]:
    """One section per heading, labelled with its path, e.g. "Returns > Timing"."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise IngestError("The Markdown file must be UTF-8 text.") from e
    _check_length(len(text))
    if "\x00" in text:
        raise IngestError("The file is not a text file.")

    lines = text.splitlines()
    if lines and lines[0].strip() == "---":  # front matter
        end = next((i for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), 0)
        lines = lines[end + 1 :] if end else lines

    sections: list[Section] = []
    path: list[tuple[int, str]] = []  # (level, title) of the open headings
    blocks: list[str] = []
    block: list[str] = []
    fence = ""

    def end_block() -> None:
        if block:
            blocks.append("\n".join(block))
            block.clear()

    def open_heading(level: int, title: str) -> None:
        end_block()
        _add_section(sections, path, blocks)
        blocks.clear()
        while path and path[-1][0] >= level:
            path.pop()
        if title:
            path.append((level, title))

    for line in lines:
        if fence:
            block.append(line)
            closing = line.strip()
            if closing.startswith(fence) and set(closing) == {fence[0]}:
                fence = ""
        elif match := _FENCE.match(line):
            fence = match[1]
            block.append(line)
        elif match := _ATX.match(line):
            open_heading(len(match[1]), _heading_title(match[2] or ""))
        elif (match := _SETEXT.match(line)) and block and not _LIST_OR_QUOTE.match(block[0]):
            title = " ".join(part.strip() for part in block)
            block.clear()
            open_heading(1 if match[1][0] == "=" else 2, title)
        elif line.strip():
            block.append(line)
        else:
            end_block()
    end_block()
    _add_section(sections, path, blocks)
    return sections


def _heading_title(text: str) -> str:
    """Drop a closing "##". Not in the pattern: that takes hours on a long run of spaces."""
    text = text.strip()
    title = text.rstrip("#")
    return title.strip() if not title or title[-1].isspace() else text


def _add_section(
    sections: list[Section], path: list[tuple[int, str]], blocks: list[str]
) -> None:
    if blocks:
        heading = " > ".join(title for _, title in path)[-MAX_HEADING_CHARS:]
        sections.append((heading or None, None, list(blocks)))


def _chunk_section(
    heading: str | None, page: int | None, blocks: Iterable[str], count: TokenCounter
) -> Iterator[Chunk]:
    budget = MAX_TOKENS - (count(heading) if heading else 0)
    current, used = "", 0
    for block in blocks:
        for separator, piece, tokens in _split(block, budget, count):
            if current and used + tokens > budget:
                yield Chunk(current, page, heading)
                # Repeat the end of the last chunk, as far as the new piece allows.
                current = _tail(current, min(OVERLAP_TOKENS, budget - tokens), count)
                used = count(current) if current else 0
            current = current + separator + piece if current else piece
            used += tokens
    if current:
        yield Chunk(current, page, heading)


def _split(
    text: str,
    budget: int,
    count: TokenCounter,
    separator: str = "\n\n",
    level: int = 0,
) -> Iterator[tuple[str, str, int]]:
    """Yield (separator before the piece, piece, tokens), each within the budget."""
    tokens = count(text)
    if tokens <= budget or len(text) < 2:
        yield separator, text, tokens
    elif level < len(_SPLITS):
        joiner, pattern = _SPLITS[level]
        parts = [p for p in re.split(pattern, text) if p.strip()]
        for i, part in enumerate(parts):
            yield from _split(part, budget, count, joiner if i else separator, level + 1)
    else:  # one enormous "word"
        half = len(text) // 2
        yield from _split(text[:half], budget, count, separator, level)
        yield from _split(text[half:], budget, count, "", level)


def _tail(text: str, limit: int, count: TokenCounter) -> str:
    """The last whole words of text that fit within limit tokens."""
    start, used = len(text), 0
    for word in reversed(list(re.finditer(r"\S+", text))):
        used += count(word.group())
        if used > limit:
            break
        start = word.start()
    return text[start:]
