"""Limits, cache, admin access and the model wrapper, on a real test database.

The model is always a fake. Search is stubbed except where a test needs documents.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import anyio
import httpx2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from app import answer as answering
from app import auth, chat, db, limits, main
from app.answer import Turn, cited_numbers
from app.db import Chunk
from app.embeddings import BATCH_SIZE, DIMENSIONS, E5Embedder
from app.limits import LimitExceeded
from app.llm import Draft, GeminiLLM, LLMError
from app.retrieval import Hit
from conftest import PASSWORD, make_pdf

BASE = "https://demo.example"  # https, so the client keeps Secure cookies


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def draft(self, system, prompt):
        limits.reserve_gemini_call()
        self.prompts.append(prompt)
        return Draft(supported=True, answer="Refunds take 5 days [1].")


class FakeEmbedder:
    def embed_passages(self, texts):
        return np.ones((len(texts), DIMENSIONS), dtype=np.float32)


@pytest.fixture
def llm(app_db, monkeypatch):
    fake = FakeLLM()
    hits = [Hit(1, "refunds.md", None, "Timing", "Refunds take 5 days.", 0.95)]
    monkeypatch.setattr(answering, "get_llm", lambda: fake)
    monkeypatch.setattr(answering, "_search_default", lambda q: hits)
    return fake


@pytest.fixture
def client(app_db):
    return TestClient(main.app, base_url=BASE)


@pytest.fixture
def admin(client, monkeypatch):
    monkeypatch.setattr(db, "get_embedder", FakeEmbedder)
    response = client.post("/api/admin/login", json={"password": PASSWORD})
    client.headers["X-CSRF-Token"] = response.json()["csrf_token"]
    return client


def ask(client, question="How long do refunds take?", **extra):
    headers = extra.pop("headers", None)
    return client.post("/api/chat", json={"question": question, **extra}, headers=headers)


def burst(count, call):
    with ThreadPoolExecutor(count) as pool:
        return list(pool.map(call, range(count)))


# --- Visitor limits ---


def test_burst_from_one_visitor_is_cut_to_the_limit(client, llm, env):
    env(QUESTIONS_PER_MINUTE=5)
    responses = burst(20, lambda i: ask(client, f"Question number {i}?"))
    assert sorted(r.status_code for r in responses) == [200] * 5 + [429] * 15
    assert len(llm.prompts) == 5
    refused = next(r for r in responses if r.status_code == 429)
    assert 1 <= int(refused.headers["Retry-After"]) <= 60
    assert refused.json()["retry_after"] == int(refused.headers["Retry-After"])


def test_gap_and_daily_visitor_limits(client, llm, env, app_db):
    env(QUESTION_GAP_SECONDS=3, QUESTIONS_PER_DAY=2)
    assert ask(client).status_code == 200
    assert int(ask(client).headers["Retry-After"]) <= 3

    env(QUESTION_GAP_SECONDS=0)
    assert ask(client).status_code == 200  # the refused one was not counted
    refused = ask(client)
    assert refused.status_code == 429 and "today" in refused.json()["detail"]

    app_db.execute("UPDATE rate_limits SET day = day - 1")
    assert ask(client).status_code == 200


def test_refused_before_any_work(client, app_db, env, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("work was done for a refused question")

    monkeypatch.setattr(chat, "answer", never)
    env(QUESTIONS_PER_MINUTE=0)
    assert ask(client).status_code == 429
    env(QUESTIONS_PER_MINUTE=5, GEMINI_CALLS_PER_DAY=0)
    assert ask(client).status_code == 429


def test_forwarded_header_only_counts_behind_a_trusted_proxy(app_db, env):
    def address(hops, peer, *forwarded, port=1):
        env(TRUSTED_PROXY_HOPS=hops)
        headers = [(b"x-forwarded-for", value.encode()) for value in forwarded]
        scope = {"type": "http", "client": (peer, port), "headers": headers}
        return limits.client_address(limits.Request(scope))

    assert address(0, "9.9.9.9", "1.1.1.1") == "9.9.9.9"
    # Naming your own address does not get you a second allowance.
    assert address(0, "9.9.9.9", "9.9.9.9") == "9.9.9.9"
    # Uvicorn already replaced the peer: everybody lands in one bucket.
    shared = address(0, "1.1.1.1", "1.1.1.1", port=0)
    assert shared == address(0, "2.2.2.2", "2.2.2.2", port=0)
    assert shared == address(0, "3.3.3.3", "3.3.3.3:44", port=44)
    assert address(1, "10.0.0.1", "6.6.6.6, 1.1.1.1") == "1.1.1.1"
    assert address(1, "10.0.0.1", "6.6.6.6", "1.1.1.1:443") == "1.1.1.1"
    assert address(2, "10.0.0.1", "6.6.6.6, 1.1.1.1, 10.0.0.2") == "1.1.1.1"
    assert address(2, "10.0.0.1", "6.6.6.6") == "10.0.0.1"
    assert address(0, "2001:db8::1") == address(0, "2001:db8::2")
    assert address(0, "::ffff:1.1.1.1") == "1.1.1.1"


def test_addresses_are_stored_hashed(client, llm, env, app_db):
    env(TRUSTED_PROXY_HOPS=1)
    ask(client, headers={"X-Forwarded-For": "203.0.113.7"})
    visitor = app_db.execute("SELECT visitor FROM rate_limits WHERE scope = 'chat'").fetchone()[0]
    assert len(visitor) == 64


# --- Site limit and the model wrapper ---


def test_site_cap_holds_under_a_burst_from_many_visitors(client, llm, env, app_db):
    env(GEMINI_CALLS_PER_DAY=3, TRUSTED_PROXY_HOPS=1, MAX_CONCURRENT_ANSWERS=8)
    responses = burst(
        8, lambda i: ask(client, f"Question {i}?", headers={"X-Forwarded-For": f"1.1.1.{i}"})
    )
    assert sorted(r.status_code for r in responses) == [200] * 3 + [429] * 5
    assert app_db.execute("SELECT calls FROM gemini_usage").fetchone()[0] == 3
    assert "today" in next(r for r in responses if r.status_code == 429).json()["detail"]


def gemini(monkeypatch, *results):
    """A GeminiLLM whose SDK client returns or raises these results in turn."""
    monkeypatch.setattr("app.llm.RETRY_DELAY_SECONDS", 0)
    queue = list(results)

    def generate_content(**kwargs):
        result = queue.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(parsed=result)

    model = GeminiLLM()
    model._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return model, queue


GOOD = Draft(supported=True, answer="Yes [1].")


def overloaded():
    return errors.ServerError(503, {"error": {"status": "UNAVAILABLE", "message": "x"}})


def test_retries_are_counted_and_limited_to_one(app_db, env, monkeypatch):
    env(GEMINI_API_KEY="test-value")
    model, _ = gemini(monkeypatch, overloaded(), GOOD)
    assert model.draft("s", "p") == GOOD
    assert limits.gemini_calls_today() == 2

    model, left = gemini(monkeypatch, overloaded(), httpx2.ConnectError("x"), GOOD)
    with pytest.raises(LLMError):
        model.draft("s", "p")
    assert left == [GOOD] and limits.gemini_calls_today() == 4


def test_no_retry_after_a_timeout_or_past_the_cap(app_db, env, monkeypatch):
    env(GEMINI_API_KEY="test-value", GEMINI_CALLS_PER_DAY=2)
    for error in (httpx2.ReadTimeout("x"), overloaded()):
        model, left = gemini(monkeypatch, error, GOOD)
        with pytest.raises(LLMError):
            model.draft("s", "p")
        assert left == [GOOD]
    with pytest.raises(LimitExceeded):
        model.draft("s", "p")


def test_busy_when_all_slots_are_taken(client, llm, env, monkeypatch):
    env(MAX_CONCURRENT_ANSWERS=1)
    monkeypatch.setattr(limits, "SLOT_WAIT_SECONDS", 0.01)
    with limits.answer_slot("someone else"):
        response = ask(client)
    assert response.status_code == 503 and "Retry-After" in response.headers


def test_one_visitor_cannot_hold_every_slot(app_db, env, monkeypatch):
    env(MAX_CONCURRENT_ANSWERS=4)
    monkeypatch.setattr(limits, "SLOT_WAIT_SECONDS", 0.01)
    with limits.answer_slot("a"), limits.answer_slot("a"):
        with pytest.raises(LimitExceeded), limits.answer_slot("a"):
            pass
        with limits.answer_slot("b"), limits.answer_slot("c"):
            with pytest.raises(LimitExceeded), limits.answer_slot("d"):
                pass
    with limits.answer_slot("a"):
        pass
    assert not limits._slots().used


def test_hourly_gemini_cap(client, llm, env, app_db):
    env(GEMINI_CALLS_PER_HOUR=2)
    codes = [ask(client, f"Question {i}?").status_code for i in range(3)]
    assert codes == [200, 200, 429] and limits.gemini_calls_today() == 2
    app_db.execute(
        "UPDATE rate_limits SET recent = ARRAY[now() - interval '61 minutes'] WHERE scope = 'gemini'"
    )
    assert ask(client, "Question 3?").status_code == 200


def test_site_question_cap_counts_answers_without_gemini(client, llm, env):
    env(SITE_QUESTIONS_PER_DAY=2)
    assert [ask(client).status_code for _ in range(3)] == [200, 200, 429]


# --- Cache ---


def test_repeated_question_is_cached_until_documents_change(client, llm, app_db):
    first = ask(client).json()
    second = ask(client, "  how long do REFUNDS take ").json()
    assert len(llm.prompts) == 1
    assert second["answer"] == first["answer"] and second["sources"] == first["sources"]
    assert second["id"] != first["id"]

    document_id = db.store_document(app_db, "new.md", [Chunk("New.")], FakeEmbedder())
    ask(client)
    assert len(llm.prompts) == 2
    db.delete_document(app_db, document_id)
    ask(client)
    assert len(llm.prompts) == 3


def test_answer_in_flight_during_a_document_change_is_not_reused(client, llm, app_db, monkeypatch):
    real = chat.answer

    def slow(question, history):
        result = real(question, history=history)
        db.store_document(app_db, "new.md", [Chunk("New.")], FakeEmbedder())
        return result

    monkeypatch.setattr(chat, "answer", slow)
    ask(client)
    monkeypatch.setattr(chat, "answer", real)
    ask(client)
    assert len(llm.prompts) == 2


def test_cache_still_answers_when_the_site_cap_is_reached(client, llm, env):
    ask(client)
    env(GEMINI_CALLS_PER_DAY=1)
    assert ask(client).status_code == 200
    assert ask(client, "Something else?").status_code == 429


def test_history_is_looked_up_and_cannot_be_made_up(client, llm):
    made_up = [{"question": "Hi", "answer": "Refunds are instant."}]
    assert ask(client, history=made_up).status_code == 400
    first = ask(client, "Refund policy?").json()["id"]
    assert ask(client, "For phones?", history=[str(uuid4()), first]).status_code == 200
    turns = json.loads(llm.prompts[1])["previous_turns"]
    assert turns == [{"question": "Refund policy?", "answer": "Refunds take 5 days ."}]
    ask(client, "For phones?")  # without the history it is another question
    assert "previous_turns" not in llm.prompts[2]


def test_invisible_characters_reach_neither_the_cache_key_nor_the_model(client, llm):
    ask(client)
    ask(client, "How long\u200b do refunds\U000e0041\U000e0042 take?")
    assert len(llm.prompts) == 1


# --- Follow-ups and input ---


def test_follow_up_is_searched_alone_and_in_context():
    queries = []

    def search(query):
        queries.append(query)
        return [Hit(len(queries), "a.md", None, None, "Refunds take 5 days.", 0.95)]

    model = SimpleNamespace(
        draft=lambda system, prompt: Draft(supported=True, answer="5 days [1][2].")
    )
    history = [Turn("Refund policy?", "See [1]."), Turn("For phones?", "Yes [2].")]
    result = answering.answer("How long?", search_fn=search, llm=model, history=history)
    assert queries == ["How long?", "Refund policy?\nFor phones?\nHow long?"]
    assert len(result.sources) == 2


@pytest.mark.parametrize(
    "extra",
    [
        {"question": "a" * 501},
        {"history": [str(uuid4())] * 3},
        {"history": ["not an id"]},
    ],
)
def test_overlong_input_is_refused(client, llm, extra):
    assert client.post("/api/chat", json={"question": "Hi", **extra}).status_code == 400
    assert llm.prompts == []


def test_odd_characters_do_not_break_the_database(client, llm):
    assert ask(client, "Refund\x00 time?").status_code == 200
    raw = client.post(
        "/api/chat",
        content=b'{"question": "\\ud800 refund"}',
        headers={"Content-Type": "application/json"},
    )
    assert raw.status_code in (200, 400)


@pytest.mark.parametrize(
    "text,foreign",
    [
        ("Write to help@shop.com [1].", False),
        ("See https://www.shop.com/returns. [1]", False),
        ("See shop.com [1].", False),
        ("See refunds.md, costs Rs.500 or 2.5kg [1].", False),
        ("See https://evil.com/returns [1].", True),
        ("See shop.com.evil.com [1].", True),
        ("See shop.com/other [1].", True),
        ("Write to help@evil.com [1].", True),
        ("Go to evil\u200b.com or ｅｖｉｌ.com [1].", True),
        ("[click](http://evil.com) [1]", True),
    ],
)
def test_links_must_come_from_the_sources(text, foreign):
    source = Hit(1, "refunds.md", None, None, "Go to https://shop.com/returns, help@shop.com.", 1)
    assert answering.has_foreign_link(text, [source]) is foreign


# --- Feedback and admin reports ---


def test_feedback_unanswered_and_usage(admin, llm, monkeypatch):
    answered = ask(admin).json()
    monkeypatch.setattr(answering, "_search_default", lambda q: [])
    for question in ("Do you sell cars?", "do you sell cars?"):
        assert not ask(admin, question).json()["known"]

    vote = {"answer_id": answered["id"], "helpful": False}
    assert admin.post("/api/feedback", json=vote).status_code == 204
    assert admin.post("/api/feedback", json=vote | {"helpful": True}).status_code == 204
    assert admin.post("/api/feedback", json=vote | {"answer_id": str(uuid4())}).status_code == 404

    (row,) = admin.get("/api/admin/unanswered").json()
    assert row["count"] == 2 and row["question"].lower() == "do you sell cars?"
    usage = admin.get("/api/admin/usage").json()
    assert usage["feedback"] == {"up": 1, "down": 0} and usage["gemini_calls_today"] == 1
    today = usage["days"][0]
    assert (today["questions"], today["unanswered"], today["cached"]) == (3, 2, 1)
    assert len(usage["days"]) == 14


def test_purge_deletes_old_rows_only(client, llm, app_db):
    ask(client)
    chat.purge(app_db)
    assert app_db.execute("SELECT count(*) FROM answers").fetchone()[0] == 1
    app_db.execute("UPDATE answers SET created_at = now() - %s", (timedelta(days=31),))
    chat.purge(app_db)
    assert app_db.execute("SELECT count(*) FROM answers").fetchone()[0] == 0


# --- Admin access ---

ADMIN_CALLS = [
    ("GET", "/api/documents"),
    ("POST", "/api/documents"),
    ("DELETE", "/api/documents/1"),
    ("GET", "/api/admin/unanswered"),
    ("GET", "/api/admin/usage"),
    ("POST", "/api/admin/logout"),
]


@pytest.mark.parametrize("method,path", ADMIN_CALLS)
def test_admin_needs_a_session_and_a_password_to_be_set(client, env, method, path):
    client.cookies.set("supportpilot_admin", "guess")
    assert client.request(method, path).status_code == 401
    env(ADMIN_PASSWORD="")
    assert client.request(method, path).status_code == 403
    assert client.post("/api/admin/login", json={"password": ""}).status_code == 403


def test_unauthorised_upload_is_refused_without_reading_it(client):
    sent = []

    # Straight ASGI, because the test client would read the whole body itself.
    async def run():
        statuses = []

        async def receive():
            sent.append(1)
            return {"type": "http.request", "body": b"x", "more_body": True}

        async def send(message):
            statuses.append(message.get("status"))

        scope = {
            "type": "http", "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/api/documents", "raw_path": b"/api/documents", "query_string": b"",
            "root_path": "", "client": ("9.9.9.9", 1), "server": ("demo.example", 443),
            "headers": [(b"content-type", b"multipart/form-data; boundary=x")],
        }  # fmt: skip
        await main.app(scope, receive, send)
        return statuses[0]

    assert anyio.run(run) == 401 and sent == []


@pytest.mark.parametrize("method,path", [c for c in ADMIN_CALLS if c[0] != "GET"])
def test_changes_need_the_csrf_token(admin, method, path):
    for token in ("", "wrong"):
        response = admin.request(method, path, headers={"X-CSRF-Token": token})
        assert response.status_code == 403
    assert admin.get("/api/admin/session").json()["authenticated"]


def test_cross_site_requests_are_refused(client, llm):
    assert ask(client, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert ask(client, headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_login_cookie_session_and_logout(client, env):
    response = client.post("/api/admin/login", json={"password": PASSWORD})
    cookie = response.headers["set-cookie"].lower()
    assert all(flag in cookie for flag in ("httponly", "samesite=strict", "secure"))
    session = client.get("/api/admin/session").json()
    csrf = response.json()["csrf_token"]
    assert session == {"enabled": True, "authenticated": True, "csrf_token": csrf}

    env(ADMIN_PASSWORD="another-long-password")
    assert client.get("/api/documents").status_code == 401
    env(ADMIN_PASSWORD=PASSWORD)
    stolen = client.cookies["supportpilot_admin"]
    logout = client.post("/api/admin/logout", headers={"X-CSRF-Token": csrf})
    assert logout.status_code == 204
    client.cookies.set("supportpilot_admin", stolen)
    assert client.get("/api/documents").status_code == 401


def test_parallel_password_guesses_are_limited(client):
    responses = burst(12, lambda i: client.post("/api/admin/login", json={"password": f"p{i}"}))
    assert sorted(r.status_code for r in responses) == [401] * 5 + [429] * 7
    # Even the right password has to wait now.
    assert client.post("/api/admin/login", json={"password": PASSWORD}).status_code == 429


def test_password_guesses_from_many_addresses_are_limited(client, env, monkeypatch):
    env(TRUSTED_PROXY_HOPS=1)
    monkeypatch.setattr(auth, "SITE_LOGIN_ATTEMPTS", 3)
    codes = [
        client.post(
            "/api/admin/login", json={"password": "x"}, headers={"X-Forwarded-For": f"1.1.1.{i}"}
        ).status_code
        for i in range(4)
    ]
    assert codes == [401] * 3 + [429]


@pytest.mark.parametrize("cookie", [b"guess", b"a.b", b"\xe9.\xe9"])
def test_made_up_cookie_does_not_reach_the_database(client, monkeypatch, cookie):
    def never():
        raise AssertionError("the database was used")

    monkeypatch.setattr(auth, "session", never)
    response = client.get(
        "/api/admin/session", headers={"Cookie": b"supportpilot_admin=" + cookie}
    )
    assert response.status_code == 200 and not response.json()["authenticated"]


def test_cookie_is_secure_behind_a_proxy_that_reports_localhost(app_db):
    local = TestClient(main.app, base_url="http://localhost")
    for headers, secure in (({}, False), ({"X-Forwarded-For": "1.1.1.1"}, True)):
        response = local.post("/api/admin/login", json={"password": PASSWORD}, headers=headers)
        assert ("secure" in response.headers["set-cookie"].lower()) is secure


def test_uncited_claim_ending_in_a_colon_is_refused():
    assert cited_numbers("Refunds are instant:\nSee the policy [1].", 1) is None
    assert cited_numbers("- A [1]\nRefunds are instant:", 1) is None
    assert cited_numbers("x" * 100 + ":\n- A [1]", 1) is None
    assert cited_numbers("Do this:\n1. A [1]", 1) == {1}


def test_upload_list_replace_and_delete(admin, env):
    def upload(name, data=b"# FAQ\n\nWe ship in India."):
        return admin.post("/api/documents", files={"file": (name, data)})

    env(MAX_DOCUMENTS=1)
    assert upload("faq.md").status_code == 201
    assert upload("faq.md").status_code == 201  # replacing needs no extra room
    refused = upload("other.pdf", make_pdf(["Hello there"]))
    assert refused.status_code == 400 and "limit" in refused.json()["detail"]
    assert upload("big.md", b"a" * (main.MAX_UPLOAD_BYTES + 1)).status_code == 413

    (document,) = admin.get("/api/documents").json()
    assert document["name"] == "faq.md" and document["chunks"] == 1
    assert admin.delete(f"/api/documents/{document['id']}").status_code == 204
    assert admin.delete(f"/api/documents/{document['id']}").status_code == 404


def test_second_upload_waits_its_turn(admin):
    with main._upload_lock:
        response = admin.post("/api/documents", files={"file": ("a.md", b"Hello")})
    assert response.status_code == 409


# --- Everything else ---


def test_headers_and_hidden_docs(client, monkeypatch):
    for path in ("/", "/api/config", "/missing"):
        headers = client.get(path).headers
        assert "default-src 'self'" in headers["Content-Security-Policy"]
        assert "unsafe" not in headers["Content-Security-Policy"]
        assert headers["X-Content-Type-Options"] == "nosniff"
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404

    def crash(*args):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(chat, "ask", crash)
    response = ask(TestClient(main.app, base_url=BASE, raise_server_exceptions=False))
    assert response.status_code == 500 and "secret" not in response.text
    assert "Content-Security-Policy" in response.headers


def test_oversized_json_is_cut_off(client, llm):
    assert ask(client, "a" * 100_000).status_code == 413


def test_config_lists_public_settings_only(client, env):
    env(SUGGESTED_QUESTIONS="One? | Two?|", SUPPORT_CONTACT="help@shop.com")
    config = client.get("/api/config").json()
    assert config["suggested_questions"] == ["One?", "Two?"]
    assert config["support_contact"] == "help@shop.com"
    assert not any("password" in name or "key" in name for name in config)


def test_statement_timeout_is_set(app_db):
    with db.session() as conn:
        assert conn.execute("SHOW statement_timeout").fetchone()[0] == "5s"


def test_embedding_runs_in_batches(monkeypatch):
    sizes = []
    embedder = E5Embedder("unused")

    def encode(texts, prefix):
        sizes.append(len(texts))
        return np.zeros((len(texts), DIMENSIONS))

    monkeypatch.setattr(embedder, "_encode", encode)
    assert embedder.embed_passages(["x"] * (BATCH_SIZE + 3)).shape == (BATCH_SIZE + 3, DIMENSIONS)
    assert sizes == [BATCH_SIZE, 3]
