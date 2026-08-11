"""Small shared helpers used by more than one feature's routes -- session
lookups, subject-slug resolution, and a citation-note formatter. Kept
separate from any one feature so importing it never creates a circular
import between feature packages.
"""
import threading
import time

from fastapi import HTTPException

from app.core import memory_db
from app.core.config import subject_from_slug
from app.core.logger import get_logger

log = get_logger("deps")


def require_session(session_id: int):
    session = memory_db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def require_subject(subject_slug_value: str) -> str:
    subject = subject_from_slug(subject_slug_value)
    if not subject:
        raise HTTPException(status_code=404, detail=f"Unknown subject slug '{subject_slug_value}'")
    return subject


def source_note(chunk: dict, fallback: str) -> str:
    """Build a real citation ('Chapter 3 > Recursion, p. 45-47') from the
    heading path and page numbers ingest.py already attaches to every
    chunk, instead of a generic canned string -- falls back to `fallback`
    only if a chunk genuinely has neither (e.g. front matter with no
    detected heading)."""
    headings = (chunk.get("headings") or "").strip()
    pages = (chunk.get("page_numbers") or "").strip()
    parts = []
    if headings:
        parts.append(headings)
    if pages:
        parts.append(f"p. {pages}")
    return ", ".join(parts) if parts else fallback


# --------------------------------------------------------------------------
# Background ingestion jobs
#
# Embedding a single large ebook can take tens of minutes (one HTTP call to
# Ollama per chunk), and a whole subject folder or "ingest everything" run
# can take hours. That's fundamentally incompatible with a single blocking
# HTTP request -- any reasonable client timeout will fire long before the
# work is done, even though the backend is still making real progress.
# Instead, ingestion runs in a background thread; the POST endpoint returns
# instantly with {"status": "started"}, and the frontend polls the
# matching GET .../status endpoint for live progress.
# --------------------------------------------------------------------------
_ingest_jobs: dict[str, dict] = {}
_ingest_jobs_lock = threading.Lock()


def start_ingest_job(job_key: str, run_fn):
    with _ingest_jobs_lock:
        existing = _ingest_jobs.get(job_key)
        if existing and existing.get("state") == "running":
            return {"status": "already_running", "job": existing}
        job = {
            "state": "running",
            "started_at": time.time(),
            "finished_at": None,
            "progress": {},
            "result": None,
            "error": None,
        }
        _ingest_jobs[job_key] = job

    def _progress_cb(update: dict):
        with _ingest_jobs_lock:
            _ingest_jobs[job_key]["progress"] = update

    def _worker():
        try:
            result = run_fn(_progress_cb)
            with _ingest_jobs_lock:
                _ingest_jobs[job_key]["state"] = "done"
                _ingest_jobs[job_key]["result"] = result
                _ingest_jobs[job_key]["finished_at"] = time.time()
        except Exception as e:  # OllamaError or anything unexpected
            log.error(f"ingest job '{job_key}' failed: {e}")
            with _ingest_jobs_lock:
                _ingest_jobs[job_key]["state"] = "error"
                _ingest_jobs[job_key]["error"] = str(e)
                _ingest_jobs[job_key]["finished_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "started", "job": _ingest_jobs[job_key]}


def ingest_job_status(job_key: str) -> dict:
    with _ingest_jobs_lock:
        job = _ingest_jobs.get(job_key)
    if not job:
        return {"state": "not_started"}
    return job
