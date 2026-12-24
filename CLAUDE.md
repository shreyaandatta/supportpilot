# SupportPilot

AI support app: upload PDF/Markdown, ask in English or Hinglish, get cited answers or "I don't know".
Portfolio project (public repo and live demo intended). No paid plans or multi-user yet.

## Stack
Python 3.13 (.venv), FastAPI, PostgreSQL + pgvector, plain HTML/JS, Gemini API (google-genai),
local embeddings: fine-tuned multilingual-e5-base in models/e5-supportpilot (gitignored).

## Commands
- Start DB: `LC_ALL=en_US.UTF-8 /opt/homebrew/opt/postgresql@18/bin/pg_ctl -D ./.pgdata18 -l ./.pgdata18/server.log -o "-p 5433" -w start`
- Tests: `.venv/bin/python -m pytest -q`
- App: `.venv/bin/uvicorn app.main:app --reload`

## Layout
app/{config,db,embeddings,retrieval,llm,answer,chat,ingest,limits,auth,security,main}.py,
static/ (chat + admin, strict CSP, no innerHTML), scripts/seed_demo.py, tests/

## Decisions
- Vector + full-text search merged with RRF; citations checked in code.
- Cutoff is permissive; the LLM does most refusing. Fine-tuned model: MIN_SIMILARITY=0.15
  (its scores are far lower). Base model: 0.74. Both set in .env.
- Changing EMBEDDING_MODEL means re-uploading all documents.
- "Train a model" = fine-tune the e5 embeddings for Hinglish on Google Colab (not on this Mac).
  Gemini (gemini-3.5-flash-lite) writes answers.
- Keys live in .env (gitignored). Never print them.

## Status (Milestone 2 built)
- 132 tests pass, 5 xfail (known retrieval gaps). Two security reviews done, findings fixed.
- Not done: publish to GitHub, choose a host (ask the user before either).
- Video on hold: user will add Blender skills and open Blender first. video/SCRIPT.md is a draft.

## Deploy notes
Set TRUSTED_PROXY_HOPS, block direct access, rate-limit at the proxy, ship the fine-tuned
weights separately (gitignored).
