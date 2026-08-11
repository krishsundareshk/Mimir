# Mimir -- backend

FastAPI backend for Mimir: upload your own PDFs into per-subject "projects",
Mimir indexes them (topic extraction + embeddings), and you can chat about
any topic grounded in your own books, plus a couple of standalone tools
(LeetCode solver, a local-code workspace mentor).

Runs entirely against a local [Ollama](https://ollama.com) instance -- no
data leaves your machine.

## Layout (feature-based)

The whole backend used to be a handful of flat top-level files. It's now a
proper package, organized by feature, so each area of functionality is
self-contained and easy to find:

```
backend/
  run.py                     # entrypoint: python run.py
  requirements.txt
  app/
    main.py                  # FastAPI app: wiring only, no business logic
    core/                    # shared infrastructure, no feature logic
      config.py              # paths, env vars, model names
      logger.py              # console + file logging (data/app.log)
      memory_db.py           # sqlite: sessions + chat history
      ollama_client.py       # thin wrapper around the Ollama HTTP API
      chroma_client.py       # per-subject vector db collections
      settings.py            # persisted user settings (explanation style)
      deps.py                # shared FastAPI helpers (session/subject
                              # lookups, citation formatting, the
                              # background-job runner used by ingestion)
    subjects/                # a "subject" = one project = one book library
      projects.py            # create/list/delete projects
      ingest.py               # PDF -> chunks -> topics -> embeddings
      topics.py               # per-subject topic checklist (extract/merge/toggle)
      introduction.py         # NEW: compiled book summary per subject
      visualize.py            # terminal pretty-printing during ingestion
      routes.py               # /subjects/* endpoints
    chat/                     # grounded Q&A + code help
      orchestrator.py         # turns a question into a Qwen/DeepSeek call
      prompts.py               # every system prompt, in one place
      retrieval.py             # vector search against a subject's chunks
      routes.py                 # /chat, /codegen, /teach, /concept,
                                 # /leetcode, /subjects/{slug}/chat, etc.
    workspace/                # "explain my own local code" feature
      workspace.py
      routes.py
    sessions/                 # chat sessions (routes.py also covers
      routes.py               # /settings and PDF export, since both are
                               # small and session-scoped)
    export/
      pdf_export.py           # renders a chat session to a PDF
    tools/                    # standalone diagnostic scripts (not part of
                               # the API; run directly for debugging
                               # ingestion/topic extraction)
      diagnose_all_subjects.py
      diagnose_raw_headings.py
      diagnose_topics.py
```

Each feature package that exposes HTTP endpoints has its own `routes.py`
(an `APIRouter`); `app/main.py` just imports and includes them. Business
logic lives in the plain modules next to each `routes.py`, not in the
route handlers themselves, so it can be tested or reused without going
through HTTP.

## What changed from the previous version

- **Removed:** the Roadmap and Mind Map features (`roadmap.py`,
  `topics.build_topic_graph`, `visualize.print_mindmap_summary`, and their
  `/roadmap` and `/mindmap` endpoints) are gone entirely.
- **Added:** `subjects/introduction.py` -- a new "Introduction" feature.
  Instead of a study-order roadmap, each subject now gets a compiled
  summary of what its books actually cover: a few narrative paragraphs on
  the subject as a whole, plus its topic checklist grouped into a handful
  of natural themes, so someone who hasn't read the books yet can see what
  the subject is about and how its pieces relate to each other. One cheap
  LLM call per subject, cached to disk, invalidated automatically on
  re-ingest, with a manual "Regenerate" endpoint. See the docstring at the
  top of `introduction.py` for the full design rationale.
- **Reorganized:** everything else moved from a flat file list into the
  `app/<feature>/` structure described above. No endpoint paths changed
  (except the removed `/roadmap*` and `/mindmap` ones and the new
  `/subjects/{slug}/introduction*` ones) -- this was a structural refactor,
  not a behavior change.

## Running it

1. Install [Ollama](https://ollama.com) and pull the models this project
   uses by default:
   ```
   ollama pull qwen2.5-coder:7b
   ollama pull qwen3:8b
   ollama pull nomic-embed-text
   ```
   (Override any of these with the `QWEN_MODEL`, `EXPLAINER_MODEL`, or
   `EMBED_MODEL` environment variables.)
2. `pip install -r requirements.txt`
3. `python run.py` -- serves the API (and the frontend, if the sibling
   `frontend/` folder is present) on `http://localhost:8000`.

Data (uploaded books, the vector db, topic checklists, chat history) is
stored under a local `data/` directory next to `run.py` by default;
override with the `AI_MENTOR_DATA_DIR` environment variable.

## API overview

All endpoints are prefixed as shown; see `/docs` (Swagger UI) once the
server is running for the full interactive schema.

| Area | Endpoints |
|---|---|
| Sessions | `POST /session`, `GET /sessions`, `GET /session/{id}/messages`, `GET /session/{id}/export` |
| Settings | `GET /settings`, `POST /settings` |
| Subjects | `GET/POST /subjects`, `DELETE /subjects/{slug}`, `POST /subjects/{slug}/upload` |
| Ingestion | `POST /subjects/{slug}/ingest`, `GET /subjects/{slug}/ingest/status`, `POST /subjects/ingest_all`, `GET /subjects/{slug}/status` |
| Topics | `GET /subjects/{slug}/topics`, `POST /subjects/{slug}/topics/toggle` |
| Introduction | `GET /subjects/{slug}/introduction`, `POST /subjects/{slug}/introduction/regenerate` |
| Subject chat | `POST /subjects/{slug}/chat`, `POST /subjects/{slug}/explain_topic`, `POST /subjects/{slug}/followup` |
| Code help | `POST /chat`, `POST /project/chat`, `POST /codegen`, `POST /teach`, `POST /concept`, `POST /route` |
| LeetCode | `POST /leetcode`, `POST /leetcode/codegen`, `POST /leetcode/teach` |
| Workspace | `POST /workspace/set`, `POST /workspace/ingest`, `GET /workspace/status` |
