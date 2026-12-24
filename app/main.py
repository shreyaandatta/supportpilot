"""HTTP API and the chat page. Run: uvicorn app.main:app"""

import logging
from contextlib import asynccontextmanager
from pathlib import PurePosixPath

import psycopg
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.answer import answer
from app.config import ROOT, get_settings
from app.db import connect, init_schema, store_document
from app.ingest import IngestError, file_extension, ingest
from app.llm import LLMError

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_QUESTION_CHARS = 2000
TOO_LARGE = f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."


@asynccontextmanager
async def lifespan(app: FastAPI):
    with connect() as conn:
        init_schema(conn)
    yield


# The body limit leaves room for multipart headers around a maximum-size file.
app = FastAPI(
    title="SupportPilot",
    lifespan=lifespan,
    max_body_size=MAX_UPLOAD_BYTES + 64 * 1024,
)


def _error(status: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status)


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, e: RequestValidationError) -> JSONResponse:
    fields = ", ".join(str(error["loc"][-1]) for error in e.errors())
    return _error(400, f"Invalid or missing input: {fields}.")


@app.exception_handler(psycopg.Error)
def database_failed(request: Request, e: psycopg.Error) -> JSONResponse:
    log.error("Database error", exc_info=e)
    return _error(503, "The database is unavailable. Try again shortly.")


@app.exception_handler(LLMError)
def llm_failed(request: Request, e: LLMError) -> JSONResponse:
    log.warning("LLM error: %s", e)
    # 503: not configured here. 502: the model service failed.
    return _error(502 if get_settings().gemini_api_key else 503, str(e))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


# Plain "def": parsing and embedding block, so FastAPI runs these in threads.
@app.post("/api/documents", status_code=201)
def upload(file: UploadFile) -> dict:
    # Browsers on Windows may send a full path.
    name = PurePosixPath((file.filename or "").replace("\\", "/")).name
    try:
        file_extension(name)
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, TOO_LARGE)
        chunks = ingest(name, data)
    except IngestError as e:
        raise HTTPException(400, str(e)) from e
    with connect() as conn:
        document_id = store_document(conn, name, chunks)
    return {"id": document_id, "name": name, "chunks": len(chunks)}


class Question(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_CHARS)


@app.post("/api/chat")
def chat(body: Question) -> dict:
    if not body.question.strip():
        raise HTTPException(400, "The question is empty.")
    result = answer(body.question)
    return {"answer": result.answer, "known": result.known, "sources": result.sources}
