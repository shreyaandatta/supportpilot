# SupportPilot

AI support app: upload PDF/Markdown, ask in English or Hinglish, get cited answers or "I don't know".
Milestone 1 only: no auth, dashboard, refunds or multi-user.

## Stack
Python 3.13 (.venv), FastAPI, PostgreSQL + pgvector, plain HTML/JS, Gemini API (google-genai),
local embeddings: fine-tuned multilingual-e5-base in models/e5-supportpilot (gitignored).

## Commands
- Start DB: `LC_ALL=en_US.UTF-8 /opt/homebrew/opt/postgresql@18/bin/pg_ctl -D ./.pgdata18 -l ./.pgdata18/server.log -o "-p 5433" -w start`
- Tests: `.venv/bin/python -m pytest -q`
- App: `.venv/bin/uvicorn app.main:app --reload`

## Layout
app/{config,db,embeddings,retrieval,llm,answer,ingest,main}.py, static/index.html, tests/

## Decisions
- Vector + full-text search merged with RRF; citations checked in code.
- Cutoff is permissive; the LLM does most refusing. Fine-tuned model: MIN_SIMILARITY=0.15
  (its scores are far lower). Base model: 0.74. Both set in .env.
- Changing EMBEDDING_MODEL means re-uploading all documents.
- "Train a model" = fine-tune the e5 embeddings for Hinglish on Google Colab (not on this Mac).
  Gemini still writes answers. User has been told this assumption.
- Keys live in .env (gitignored). Never print them.

## Status (Milestone 1 done)
- 67 tests pass, 5 xfail. Upload, cited answers and "I don't know" checked live.
- Fine-tuned in Colab (training/colab_train.py, data in training/data.jsonl). Held-out synthetic,
  dense only: Hinglish recall@1 0.33 -> 0.54, recall@6 0.69 -> 0.91; English @1 0.59 -> 0.64.
- Model backup: ~/Downloads/e5-supportpilot.zip.

## Next step
Try real business docs and real customer questions; recheck the cutoff. Nothing committed yet.
