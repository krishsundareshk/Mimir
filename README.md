# Mimir

Mimir is a local, self-hosted tool for turning a folder of PDFs into
something you can actually query — a per-project index that extracts the
real topic structure of your documents, lets you ask grounded questions
about them, and gives you a compiled overview of what's actually in there
before you dig into any one part of it.

It's not built around any one kind of document. A "project" in Mimir is
just a folder of PDFs and a chat interface — that works equally well for a
stack of textbooks, a company's internal manuals and reports, a set of
whitepapers, meeting notes, or any other PDF material you want to be able
to ask questions about later without re-reading it. Everything runs
against a local [Ollama](https://ollama.com) instance, so none of it
leaves your machine.

Two smaller, standalone tools ship alongside the main project workflow: a
LeetCode-style problem solver/teacher, and a "workspace" mode that points
at a local code folder and answers questions grounded in your own
codebase instead of an indexed PDF library.

---

## What it actually does

- **Create a project, drop in PDFs.** Each project gets its own isolated
  index — nothing from one project ever bleeds into another.
- **Indexing extracts real structure, not just text.** PDFs are parsed
  for their actual heading hierarchy and page numbers (not naive
  page-by-page text dumps), chunked, and embedded. Every chunk keeps its
  heading path and page numbers, so later answers can cite exactly where
  something came from.
- **Topics are extracted and merged, not hardcoded.** Headings across all
  of a project's documents are turned into a topic checklist, and
  duplicate concepts across different documents are merged by content
  similarity, not just by matching heading text — so if two different
  files each have a section that's really about the same thing, they
  collapse into one checklist entry instead of two.
- **Every question is grounded in retrieval.** Clicking a topic, or
  asking a question in a project, runs a vector search against that
  project's own chunks and answers from what's actually retrieved, with
  citations back to the source document and page. It's not answering from
  general model knowledge alone.
- **Introduction: a compiled summary before you dig in.** Each project
  gets a short, generated overview of what its documents cover as a
  whole and how the extracted topics relate to each other, grouped into
  a handful of natural themes — useful for getting oriented before
  reading anything, the way a good introduction or executive summary
  would.
- **Progress tracking.** Mark topics done as you go; progress is tracked
  per project.
- **Export to PDF.** Any chat thread — a whole project's history, one
  topic's thread, or a LeetCode session — can be exported as a formatted
  PDF.

---

## Design choices

A few decisions worth explaining, since they shape how the code is laid
out and why certain things work the way they do:

**Everything runs locally, against Ollama.** No API keys, no data leaving
the machine, no per-request cost. The tradeoff is that model calls are
slower than a hosted API and constrained by local VRAM — several design
choices below exist specifically to work within that constraint.

**Two models split the work.** A coding-oriented model (`qwen2.5-coder:7b`
by default) generates code; a larger explainer model (`qwen3:8b` by
default) writes the actual teaching/explanation text. Code-help questions
get both calls in sequence, generation and explanation, rather than one
model trying to do both jobs in one pass.

**Progressive endpoints instead of one long request.** Rather than a
single call that blocks until code, then an explanation, then sources are
all ready, the code-help flow exposes separate `/codegen` and `/teach`
(or `/concept`) endpoints, each its own round trip. The UI shows the
generated code the moment it's ready, then streams in the explanation
next, instead of one opaque wait with no visible progress.

**Ingestion runs as a background job, not a blocking request.** Embedding
a large PDF, or a whole project of them, can take a long time — far
longer than any sane HTTP timeout. `POST /subjects/{slug}/ingest` starts
a background thread and returns immediately; the frontend polls a
matching `/ingest/status` endpoint. This also means you can navigate
around the app while a large project indexes in the background.

**Topic merging is embedding-based, not string matching.** Two headings
worded completely differently can be the same underlying topic; two
headings that share words can be different topics. Topics are clustered
by the semantic similarity of their content, so the checklist reflects
what a document is actually about rather than how its author happened to
title a section.

**Every retrieval-backed answer carries real citations.** Because each
chunk keeps its source document, heading path, and page numbers from
ingestion, every answer that's grounded in retrieval can cite exactly
where it came from — not a generic "from your documents" — which matters
if you actually need to go check the source.

**Each project is fully isolated.** Separate vector-db collection,
separate topic checklist, separate book folder, per project. Nothing you
ask in one project can retrieve context from another.

**Feature-based code organization.** Both the backend and frontend are
organized by feature area rather than by file type — everything to do
with, say, the topic checklist or the chat flow lives together in one
place, rather than being split across a generic `routes/`, `models/`,
`utils/` structure. See the READMEs inside `backend/` and `frontend/` for
the full breakdown of each.

**A global exception handler that never fails silently.** Any unhandled
backend error is logged with a full traceback and surfaced to the
frontend as an actual message, instead of a bare, unexplained 500.

---

## Project layout

```
Mimir/
  backend/              FastAPI app -- see backend/README.md
    app/
      core/               config, logging, the SQLite session store,
                           the ChromaDB vector store, the Ollama client
      subjects/            projects, ingestion, topic checklist,
                            the Introduction feature
      chat/                 grounded Q&A, code help, LeetCode
      workspace/             "explain my own local code" mode
      sessions/               chat sessions, settings, PDF export
      export/                  PDF rendering
      main.py                  app wiring
    run.py
    requirements.txt
  frontend/              Plain HTML/CSS/JS, no build step -- see frontend/README.md
    index.html
    css/                  one file per feature area
    js/                    one ES module per feature area
  data/                  created at runtime: chat history, topic
                          checklists, workspace config (see below)
  Books/                 created at runtime: your uploaded PDFs, one
                          folder per project
  vector_db/             created at runtime: the embedded/indexed chunks
  exports/               created at runtime: exported PDFs
  start_mimir.vbs / .ps1 / start_mimir_debug.bat / stop_mimir.bat
                          Windows launcher scripts (optional -- see below)
```

`data/`, `Books/`, `vector_db/`, and `exports/` are created next to
`backend/` the first time you run the app; none of it is checked into the
repo. Override where they're created with the `AI_MENTOR_DATA_DIR`
environment variable if you want them somewhere else.

---

## Requirements

- **Python 3.10+**
- **[Ollama](https://ollama.com)**, installed and running, with:
  ```bash
  ollama pull qwen2.5-coder:7b     # code generation
  ollama pull qwen3:8b             # explanations / teaching
  ollama pull nomic-embed-text     # embeddings
  ```
  (Override any of these with the `QWEN_MODEL`, `EXPLAINER_MODEL`, or
  `EMBED_MODEL` environment variables.)

## Running it

```bash
pip install -r requirements.txt
cd backend
python run.py
```
Then open `http://localhost:8000`.

**On Windows**, you can skip the terminal entirely: double-click
`create_desktop_shortcut.bat` once to create a desktop icon, then
double-click that icon any time to start the app and open it in your
browser with no terminal window. `stop_mimir.bat` stops it; if it won't
start, `start_mimir_debug.bat` keeps a window open showing exactly what's
happening and installs any missing dependencies for you.

## Using it

1. **New project** → give it a name and (optional) description.
2. Open it, go to **Files**, and drop in PDFs.
3. Click **Index**. This extracts topics from the real document
   structure, embeds every chunk, and merges topics across all the
   documents in the project by content.
4. **Introduction** for a compiled overview of what the project's
   documents actually cover; **Chat** to click into any topic for a
   grounded explanation, or ask anything about the project directly.

Deleting a project (Files tab → Danger zone) removes its documents,
index, and topic checklist together.

---

## API overview

Full interactive schema at `/docs` once the server is running.

| Area | Endpoints |
|---|---|
| Sessions | `POST /session`, `GET /sessions`, `GET /session/{id}/messages`, `GET /session/{id}/export` |
| Settings | `GET /settings`, `POST /settings` |
| Projects | `GET/POST /subjects`, `DELETE /subjects/{slug}`, `POST /subjects/{slug}/upload` |
| Ingestion | `POST /subjects/{slug}/ingest`, `GET /subjects/{slug}/ingest/status`, `POST /subjects/ingest_all`, `GET /subjects/{slug}/status` |
| Topics | `GET /subjects/{slug}/topics`, `POST /subjects/{slug}/topics/toggle` |
| Introduction | `GET /subjects/{slug}/introduction`, `POST /subjects/{slug}/introduction/regenerate` |
| Project chat | `POST /subjects/{slug}/chat`, `POST /subjects/{slug}/explain_topic`, `POST /subjects/{slug}/followup` |
| Code help | `POST /chat`, `POST /project/chat`, `POST /codegen`, `POST /teach`, `POST /concept`, `POST /route` |
| LeetCode | `POST /leetcode`, `POST /leetcode/codegen`, `POST /leetcode/teach` |
| Workspace | `POST /workspace/set`, `POST /workspace/ingest`, `GET /workspace/status` |
