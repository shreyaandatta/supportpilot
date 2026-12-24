# SupportPilot

AI support app: upload PDF/Markdown, ask in English or Hinglish, get cited answers or "I don't know".
Portfolio project (public repo and live demo intended). No paid plans or multi-user yet.

## Stack
Python 3.13 (.venv), FastAPI, PostgreSQL + pgvector, plain HTML/JS, Gemini API (google-genai),
embeddings: fine-tuned multilingual-e5-base as quantized ONNX (no PyTorch at runtime).

## Commands
- Start DB: `LC_ALL=en_US.UTF-8 /opt/homebrew/opt/postgresql@18/bin/pg_ctl -D ./.pgdata18 -l ./.pgdata18/server.log -o "-p 5433" -w start`
- Tests: `.venv/bin/python -m pytest -q`
- App: `.venv/bin/uvicorn app.main:app --reload`
- Deps: pyproject.toml + uv.lock (dev: requirements-dev.txt)

## Layout
app/ (backend), static/ (site, chat, admin; vendored libs in static/vendor via scripts/vendor_web.sh),
static/models/ (GLBs + node.json), design/BRIEF.md (look), scripts/, tests/

## Decisions
- Vector + full-text search merged with RRF; citations checked in code.
- Cutoff is permissive (MIN_SIMILARITY=0.18); Gemini (gemini-3.5-flash-lite) does most refusing.
- Changing the embedding model means re-embedding all documents (scripts/prepare_db.py).
- Strict CSP, self only; no innerHTML. Chat and login need proof of work (static/js/pow.js).
- Keys live in .env (gitignored). Never print them.
- 3D: ONLY the `sculptor` agent (Opus 5.6) makes or edits models, with the installed Blender skills,
  by sculpting. Never build geometry in code (a hook blocks it). No exceptions.

## Status
- 149 tests pass, 5 xfail (known retrieval gaps). Website redesigned.
- Live: https://supportpilot-eta.vercel.app (Vercel + Neon; a push to main deploys). Model: release `model-v1`.
  Firewall: 3 custom rules + bot protection, so scripts get 429 challenges. Steps in README.

## Video (hold lifted 2026-12-24)
- 3D highlight video of the product, made by the `sculptor` agent (Opus 5.6) in the open Blender.
- Blender skills for all 3D work (same sculpt-only rule); HyperFrames skills for edit, titles and sound.
- On-screen text and music, no voiceover. Cuts, zooms, frames. Real website screenshots only.
- Invent no metrics, customers or claims. Script: video/SCRIPT.md. Output: video/out/.
- Renders and .blend files stay out of git. Don't publish the video unless the user asks.
