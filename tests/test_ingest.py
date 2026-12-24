"""Extraction, chunking and endpoint validation. No database, no Gemini."""

import io
import time
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app import auth, chat, main
from app.answer import Answer, Source
from app.config import ROOT
from app.embeddings import count_tokens
from app.ingest import MAX_TOKENS, OVERLAP_TOKENS, IngestError, ingest
from app.llm import LLMError
from conftest import make_pdf

client = TestClient(main.app)  # no "with": startup would need a database


def words(text):
    return len(text.split())


def test_markdown_keeps_heading_paths():
    chunks = ingest(
        "a.md",
        b"---\ntitle: x\n---\nIntro.\n\n# Returns\n\n## Timing\n\nFive days.\n\n"
        b"```sh\n# not a heading\n```\n\nShipping\n========\n\nFree. ##\n\n---\n",
        words,
    )
    assert [c.heading for c in chunks] == [None, "Returns > Timing", "Shipping"]
    assert chunks[0].text == "Intro."
    assert "# not a heading" in chunks[1].text
    assert all(c.page is None for c in chunks)


def test_long_section_is_split_on_paragraphs_with_overlap():
    paragraphs = [" ".join(f"p{p}w{w}" for w in range(100)) for p in range(12)]
    chunks = ingest("a.md", ("# Big\n\n" + "\n\n".join(paragraphs)).encode(), words)
    assert len(chunks) > 1
    assert all(c.heading == "Big" and words(c.heading) + words(c.text) <= MAX_TOKENS for c in chunks)
    for before, after in zip(chunks, chunks[1:]):
        assert after.text.split()[:OVERLAP_TOKENS] == before.text.split()[-OVERLAP_TOKENS:]
    assert all(any(p in c.text for c in chunks) for p in paragraphs)


@pytest.mark.parametrize(
    "body",
    [
        "Refund 5 din mein aata hai. " * 400,
        "रिफंड पाँच दिन में आता है। " * 300,
        "x9$" * 3000,  # no spaces at all
        "| a | b |\n" * 600,
    ],
    ids=["hinglish", "hindi", "no-spaces", "table"],
)
def test_chunks_fit_the_real_model(body):
    chunks = ingest("a.md", f"# Refunds\n\n{body}".encode())
    assert len(chunks) > 1
    for c in chunks:
        # +10: the model also sees "passage: " and its special tokens.
        assert count_tokens(f"{c.heading}\n{c.text}") + 10 <= 512


def test_pdf_keeps_page_numbers():
    chunks = ingest("Manual.PDF", make_pdf(["Warranty lasts one year.", "", "Call (support)."]), words)
    assert [(c.page, c.text) for c in chunks] == [
        (1, "Warranty lasts one year."),
        (3, "Call (support)."),
    ]


def encrypted_pdf():
    writer = PdfWriter(clone_from=io.BytesIO(make_pdf(["Secret."])))
    writer.encrypt("pw", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize(
    "name,data,message",
    [
        ("scan.pdf", make_pdf([""]), "Scanned"),
        ("numbers.pdf", make_pdf(["1", "2"]), "Scanned"),
        ("bad.pdf", b"not a pdf", "not a valid PDF"),
        ("broken.pdf", b"%PDF-1.4\ngarbage", "could not be read|no extractable text"),
        ("locked.pdf", encrypted_pdf(), "password"),
        ("empty.md", b"", "empty"),
        ("headings.md", b"# Title\n\n## Sub\n", "no text"),
        ("latin.md", b"caf\xe9", "UTF-8"),
        ("binary.md", b"a\x00b", "not a text file"),
        ("a.docx", b"hello", "Only PDF"),
    ],
)
def test_unusable_files_are_rejected(name, data, message):
    with pytest.raises(IngestError, match=message):
        ingest(name, data, words)


@pytest.fixture
def stored(monkeypatch):
    calls = []
    monkeypatch.setitem(main.app.dependency_overrides, auth.require_admin, lambda: None)
    monkeypatch.setattr(main, "session", lambda: nullcontext())
    monkeypatch.setattr(main, "lease", lambda *args: nullcontext(True))
    monkeypatch.setattr(
        main, "store_document", lambda conn, name, chunks: calls.append((name, chunks)) or 7
    )
    return calls


def post_file(name, data):
    return client.post("/api/documents", files={"file": (name, data)})


def test_upload_stores_chunks_under_the_bare_file_name(stored):
    response = post_file("C:\\docs\\faq.md", b"# FAQ\n\nWe ship in India.")
    assert response.status_code == 201
    assert response.json() == {"id": 7, "name": "faq.md", "chunks": 1}
    assert stored[0][0] == "faq.md"


@pytest.mark.parametrize(
    "name,data,status",
    [
        ("a.exe", b"x", 400),
        ("a.pdf", b"nope", 400),
        ("a.md", b"", 400),
        ("a.md", b"a" * (main.MAX_UPLOAD_BYTES + 1), 413),
        ("a.md", b"a" * (main.MAX_UPLOAD_BYTES + 100_000), 413),
    ],
    ids=["type", "content", "empty", "over-limit", "huge-body"],
)
def test_bad_uploads_are_refused(stored, name, data, status):
    response = post_file(name, data)
    assert response.status_code == status
    # An oversized body is cut off before the app, with a plain-text reply.
    assert response.text and stored == []


@pytest.mark.parametrize(
    "body", [{}, {"question": "  "}, {"question": 5}, {"question": "a" * 2001}]
)
def test_bad_questions_are_400(body):
    assert client.post("/api/chat", json=body).status_code == 400


def test_missing_file_is_400(stored):
    assert client.post("/api/documents").status_code == 400


@pytest.fixture
def no_proof(monkeypatch):
    monkeypatch.setattr(main.proof, "check", lambda *args: None)


def test_chat_returns_answer_and_sources(monkeypatch, no_proof):
    source = Source(1, "faq.md", None, "FAQ", "We ship in India.")
    result = {"id": "x", **asdict(Answer("India only [1].", [source], True))}
    monkeypatch.setattr(chat, "ask", lambda *args: result)
    body = client.post("/api/chat", json={"question": "Where?"}).json()
    assert body["known"] and body["sources"][0]["document"] == "faq.md"


@pytest.mark.parametrize("key,status", [("test-value", 502), ("", 503)])
def test_llm_failures_hide_the_cause(monkeypatch, env, no_proof, key, status):
    def fail(*args):
        raise LLMError("Gemini request failed.")

    env(GEMINI_API_KEY=key)
    monkeypatch.setattr(chat, "ask", fail)
    response = client.post("/api/chat", json={"question": "Where?"})
    assert response.status_code == status
    assert "Gemini" not in response.text and response.json()["detail"]


def test_database_down_is_503(monkeypatch, no_proof):
    def down(*args):
        raise main.psycopg.OperationalError("connection refused to secret-host")

    monkeypatch.setattr(chat, "ask", down)
    response = client.post("/api/chat", json={"question": "Where?"})
    assert response.status_code == 503
    assert "secret-host" not in response.text


def test_page_is_served_and_never_uses_inner_html():
    assert client.get("/").status_code == 200
    assert "innerHTML" not in (ROOT / "static" / "index.html").read_text()


def test_document_limits(env):
    env(MAX_PDF_PAGES=2, MAX_DOCUMENT_CHARS=1000, MAX_CHUNKS=3)
    for name, data, message in [
        ("a.pdf", make_pdf(["one", "two", "three"]), "too many pages"),
        ("a.pdf", make_pdf(["word " * 300]), "too much text"),
        ("a.md", b"a" * 1001, "too much text"),
        ("a.md", b"# H\n\ntext\n\n" * 4, "too long"),
    ]:
        with pytest.raises(IngestError, match=message):
            ingest(name, data)


def test_long_heading_line_is_read_quickly():
    start = time.monotonic()
    text = "# a" + " " * 200_000 + "x ##\n\nHello\n\n# C#\n\nHi"
    chunks = ingest("a.md", text.encode(), count=lambda t: len(t.split()))
    assert time.monotonic() - start < 2
    assert chunks[0].heading.endswith("x") and chunks[1].heading == "C#"


def test_pdf_that_takes_too_long_is_refused(monkeypatch):
    # Expires during the first page, not between pages.
    clock = iter([0, 0])
    fake = SimpleNamespace(monotonic=lambda: next(clock, 1000))
    monkeypatch.setattr("app.ingest.time", fake)
    with pytest.raises(IngestError, match="complex"):
        ingest("a.pdf", make_pdf(["Hello"]))
