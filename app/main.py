"""HTTP API and pages. Run: uvicorn app.main:app"""

import asyncio
import logging
import re
import unicodedata
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import Annotated
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from psycopg_pool import PoolTimeout
from starlette.datastructures import UploadFile

from app import auth, chat, proof, setup
from app.config import ROOT, get_settings
from app.db import (
    DocumentLimitError,
    connect,
    delete_document,
    ensure_schema,
    get_pool,
    lease,
    list_documents,
    session,
    store_document,
)
from app.embeddings import get_embedder
from app.ingest import IngestError, file_extension, ingest
from app.limits import LimitExceeded, Visitor, identify, take
from app.llm import LLMError
from app.proof import Proof
from app.security import HEADERS, SecurityMiddleware

log = logging.getLogger(__name__)

STATIC = ROOT / "static"
MAX_UPLOAD_BYTES = get_settings().max_upload_mb * 1024 * 1024
MAX_BODY_BYTES = 64 * 1024  # everything except uploads
MAX_NAME_CHARS = 200
MAX_HISTORY_TURNS = 2
FEEDBACK_PER_MINUTE = 20
PURGE_SECONDS = 3600
UPLOAD_LEASE_SECONDS = 300  # as long as a request can last on Vercel


async def _purge_regularly() -> None:
    def run() -> None:
        with session() as conn:
            chat.purge(conn)

    while True:
        try:
            await run_in_threadpool(run)
        except Exception:
            log.exception("Purging old rows failed")
        await asyncio.sleep(PURGE_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not get_settings().admin_password:
        log.warning("ADMIN_PASSWORD is unset or too short: admin access is off")
    with connect() as conn:
        ensure_schema(conn)
        setup.warn_if_outdated(conn)
    pool = get_pool()
    purging = asyncio.create_task(_purge_regularly())
    yield
    purging.cancel()
    pool.close()


app = FastAPI(
    title="SupportPilot",
    lifespan=lifespan,
    max_body_size=MAX_BODY_BYTES,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(SecurityMiddleware)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

CurrentVisitor = Annotated[Visitor, Depends(identify)]
admin_only = [Depends(auth.require_admin)]


# --- Errors: details go to the log, visitors get a plain sentence ---


def _error(status: int, detail: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, e: RequestValidationError) -> JSONResponse:
    fields = ", ".join(str(error["loc"][-1]) for error in e.errors())
    return _error(400, f"Invalid or missing input: {fields}.")


@app.exception_handler(LimitExceeded)
def limit_exceeded(request: Request, e: LimitExceeded) -> JSONResponse:
    return JSONResponse(
        {"detail": str(e), "retry_after": e.retry_after},
        status_code=e.status,
        headers={"Retry-After": str(e.retry_after)},
    )


@app.exception_handler(proof.PowError)
def proof_refused(request: Request, e: proof.PowError) -> JSONResponse:
    return _error(428, str(e))  # only used here: pow.js then tries once more


@app.exception_handler(PoolTimeout)
@app.exception_handler(psycopg.Error)
def database_failed(request: Request, e: psycopg.Error) -> JSONResponse:
    log.error("Database error", exc_info=e)
    return _error(503, "The service is unavailable. Please try again shortly.")


@app.exception_handler(LLMError)
def llm_failed(request: Request, e: LLMError) -> JSONResponse:
    log.warning("LLM error: %s", e)
    # 503: not configured here. 502: the model service failed.
    status = 502 if get_settings().gemini_api_key else 503
    return _error(status, "The assistant could not answer right now. Please try again shortly.")


@app.exception_handler(Exception)
def unexpected(request: Request, e: Exception) -> JSONResponse:
    # Runs outside the middleware, so it adds the headers itself. Uvicorn logs the error.
    return _error(500, "Something went wrong. Please try again.", HEADERS)


# --- Pages ---


def _page(name: str) -> FileResponse:
    path = STATIC / name
    if not path.is_file():
        raise HTTPException(404, "Not found.")
    return FileResponse(path)


@app.get("/")
def index() -> FileResponse:
    return _page("index.html")


@app.get("/admin")
def admin_page() -> FileResponse:
    return _page("admin.html")


# --- Visitors ---


def _clean(text: str) -> str:
    """Drop what Postgres rejects (NUL, half surrogate pairs), other control characters
    and invisible ones, which can hide instructions or make a repeat look new."""
    text = text.encode("utf-8", "replace").decode()
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return re.sub(r"[^\S\n\t ]|[\x00-\x08\x0e-\x1f\x7f]", " ", text).strip()


class Question(BaseModel):
    question: str
    pow: Proof | None = None
    # Ids of earlier answers. The text comes from our own log, never from the browser.
    history: list[UUID] = Field(default=[], max_length=MAX_HISTORY_TURNS)


class Feedback(BaseModel):
    answer_id: UUID
    helpful: bool


@app.get("/api/config")
def public_config() -> dict:
    s = get_settings()
    return {
        "suggested_questions": s.suggested_questions,
        "support_contact": s.support_contact or None,
        "max_question_chars": s.max_question_chars,
        "max_history_turns": MAX_HISTORY_TURNS,
        "questions_per_minute": s.questions_per_minute,
        "questions_per_day": s.questions_per_day,
        "max_upload_mb": s.max_upload_mb,
    }


@app.get("/api/challenge")
def challenge(purpose: Annotated[proof.Purpose, Query(alias="for")] = "chat") -> dict:
    if purpose == "chat":
        get_embedder().warm_up()  # a question is likely to follow
    return proof.new_challenge(purpose)


@app.post("/api/chat")
def ask_question(body: Question, visitor: CurrentVisitor) -> dict:
    question = _clean(body.question)
    limit = get_settings().max_question_chars
    if not question:
        raise HTTPException(400, "The question is empty.")
    if len(body.question) > limit:
        raise HTTPException(400, f"Please keep the question under {limit} characters.")
    proof.check("chat", body.pow)
    return chat.ask(question, body.history, visitor)


@app.post("/api/feedback", status_code=204)
def feedback(body: Feedback, visitor: CurrentVisitor) -> None:
    take("feedback", visitor.id, per_window=FEEDBACK_PER_MINUTE)
    if not chat.save_feedback(body.answer_id, body.helpful):
        raise HTTPException(404, "That answer was not found.")


# --- Admin ---


class Login(BaseModel):
    password: str = Field(max_length=200)
    pow: Proof | None = None


@app.post("/api/admin/login")
def login(body: Login, request: Request, response: Response, visitor: CurrentVisitor) -> dict:
    return {"csrf_token": auth.login(request, response, visitor, body.password, body.pow)}


@app.get("/api/admin/session")
def admin_session(request: Request) -> dict:
    csrf = auth.current_csrf(request)
    return {
        "enabled": bool(get_settings().admin_password),
        "authenticated": csrf is not None,
        "csrf_token": csrf,
    }


@app.post("/api/admin/logout", status_code=204, dependencies=admin_only)
def logout(request: Request, response: Response) -> None:
    auth.logout(request, response)


@app.get("/api/admin/unanswered", dependencies=admin_only)
def unanswered(limit: Annotated[int, Query(ge=1, le=200)] = 50) -> list[dict]:
    return chat.unanswered(limit)


@app.get("/api/admin/usage", dependencies=admin_only)
def usage() -> dict:
    return chat.usage()


@app.get("/api/documents", dependencies=admin_only)
def documents() -> list[dict]:
    with session() as conn:
        return list_documents(conn)


@app.delete("/api/documents/{document_id}", status_code=204, dependencies=admin_only)
def remove_document(document_id: Annotated[int, Field(ge=1, lt=2**63)]) -> None:
    with session() as conn:
        if not delete_document(conn, document_id):
            raise HTTPException(404, "That document was not found.")


def _store(name: str, data: bytes) -> dict:
    # One at a time: parsing and embedding are heavy.
    with lease("upload", UPLOAD_LEASE_SECONDS) as free:
        if not free:
            raise HTTPException(409, "Another upload is still being processed.")
        try:
            chunks = ingest(name, data)
            with session() as conn:
                document_id = store_document(conn, name, chunks)
        except (IngestError, DocumentLimitError) as e:
            raise HTTPException(400, str(e)) from e
    return {"id": document_id, "name": name, "chunks": len(chunks)}


# The body limit leaves room for multipart headers around a maximum-size file.
@app.post(
    "/api/documents",
    status_code=201,
    dependencies=admin_only,
    max_body_size=MAX_UPLOAD_BYTES + 64 * 1024,
)
async def upload(request: Request) -> dict:
    # Not an UploadFile parameter: FastAPI would read the body before checking the login.
    async with request.form(max_files=1, max_fields=1) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(400, "Invalid or missing input: file.")
        # Browsers on Windows may send a full path.
        name = _clean(PurePosixPath((file.filename or "").replace("\\", "/")).name)
        if len(name) > MAX_NAME_CHARS:
            raise HTTPException(400, "The file name is too long.")
        try:
            file_extension(name)
        except IngestError as e:
            raise HTTPException(400, str(e)) from e
        data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"The file is larger than {get_settings().max_upload_mb} MB.")
    return await run_in_threadpool(_store, name, data)
