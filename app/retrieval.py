"""Hybrid search: vector similarity and keywords, merged by reciprocal rank."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import psycopg
from psycopg.rows import dict_row

from app.config import get_settings
from app.embeddings import Embedder, get_embedder

CANDIDATES = 20  # taken from each search before merging
RRF_K = 60

# The 'simple' text config keeps stopwords, and with OR semantics "is" or "hai"
# would match nearly every chunk, so drop them from the query.
HINGLISH_WORDS = frozenset(
    "kya kyu kyun kyon kaise kaisa kaisi kab kahan kaha kaun kitna kitne kitni "
    "hai hain hoga hogi hota hoti tha thi mera meri mere mujhe mujhko hum humein "
    "aap aapka aapki aapke apna apni apne ka ki ke ko se mein aur ya yeh ye woh "
    "wo nahi nahin karna karne karu karun karo karein kar sakta sakti sakte "
    "raha rahi rahe chahiye liye agar toh bhi hua hui batao bataiye".split()
)
ENGLISH_WORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it me my of on "
    "or our the there this that to was we what when where which who why will with "
    "you your main par".split()
)
STOPWORDS = sorted(HINGLISH_WORDS | ENGLISH_WORDS)

_COLUMNS = """c.id, d.name AS document, c.page, c.heading, c.text,
    1 - (c.embedding <=> %(vector)s) AS similarity"""

VECTOR_SQL = f"""
SELECT {_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.document_id
ORDER BY c.embedding <=> %(vector)s, c.id LIMIT %(limit)s
"""

# Postgres parses the question exactly as it parsed the chunks; the lexemes are
# then quoted and joined with OR. No lexemes left gives NULL, which matches nothing.
OR_QUERY = r"""
SELECT string_agg(
    '''' || replace(replace(lexeme, '\', '\\'), '''', '''''') || '''', ' | '
)::tsquery AS q
FROM unnest(to_tsvector('simple', %(question)s::text))
WHERE lexeme <> ALL(%(stopwords)s::text[])
"""

KEYWORD_SQL = f"""
WITH query AS ({OR_QUERY})
SELECT {_COLUMNS}
FROM query, chunks c JOIN documents d ON d.id = c.document_id
WHERE c.tsv @@ query.q
ORDER BY ts_rank(c.tsv, query.q) DESC, c.id LIMIT %(limit)s
"""


@dataclass(frozen=True)
class Hit:
    id: int
    document: str
    page: int | None
    heading: str | None
    text: str
    similarity: float  # cosine, also filled in for keyword matches


def rrf_merge(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Merge ranked id lists, best first. Ties keep first-seen order."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def search(
    conn: psycopg.Connection,
    question: str,
    k: int | None = None,
    embedder: Embedder | None = None,
    vector: np.ndarray | None = None,
) -> list[Hit]:
    """Return the k best chunks, best first.

    Pass `vector` to embed before taking a database connection.
    """
    question = question.replace("\x00", "")
    if vector is None:
        vector = (embedder or get_embedder()).embed_query(question)
    params = {
        "vector": vector,
        "question": question,
        "stopwords": STOPWORDS,
        "limit": CANDIDATES,
    }
    hits: dict[int, Hit] = {}
    rankings = []
    with conn.cursor(row_factory=dict_row) as cur:
        for sql in (VECTOR_SQL, KEYWORD_SQL):
            found = [Hit(**row) for row in cur.execute(sql, params)]
            hits.update((h.id, h) for h in found)
            rankings.append([h.id for h in found])
    return [hits[i] for i in rrf_merge(rankings)[: k or get_settings().top_k]]
