import os

from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel

from app.core.config import subject_slug, subject_books_dir
from app.core.deps import require_subject, start_ingest_job, ingest_job_status
from app.subjects import projects as projects_module
from app.subjects import topics as topics_module
from app.subjects import introduction as introduction_module
from app.subjects.ingest import ingest_subject, ingest_all_subjects, subject_status

router = APIRouter(prefix="/subjects", tags=["subjects"])


class CreateProjectRequest(BaseModel):
    name: str
    description: str = ""


class IngestFilesRequest(BaseModel):
    files: list[str] | None = None  # None/omitted = index everything pending


class TopicToggleRequest(BaseModel):
    topic: str
    done: bool


# --------------------------------------------------------------------------
# Subjects / projects
#
# Each subject has its own isolated vector db (Books/<Subject>/*.pdf), its
# own manifest, and its own topic checklist.
# --------------------------------------------------------------------------
@router.get("")
def list_subjects():
    """All projects with slug, book/chunk counts, and topic progress --
    everything the frontend needs to render the project list."""
    out = []
    for project in projects_module.list_projects():
        subject = project["name"]
        status = subject_status(subject)
        progress = topics_module.progress_summary(subject)
        out.append({
            "subject": subject,
            "slug": subject_slug(subject),
            "description": project.get("description", ""),
            "created_at": project.get("created_at"),
            "total_files": status["total_files"],
            "total_chunks": status["total_chunks"],
            "topics_total": progress["total"],
            "topics_done": progress["done"],
        })
    return out


@router.post("")
def create_subject(req: CreateProjectRequest):
    """Create a new project. Projects are created from the UI, each with
    its own Books/<name>/ folder to upload PDFs into and its own isolated
    vector db + topic checklist."""
    try:
        project = projects_module.create_project(req.name, req.description)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "subject": project["name"],
        "slug": project["slug"],
        "description": project.get("description", ""),
        "created_at": project.get("created_at"),
        "total_files": 0,
        "total_chunks": 0,
        "topics_total": 0,
        "topics_done": 0,
    }


@router.delete("/{subject_slug_value}")
def delete_subject(subject_slug_value: str, delete_files: bool = True):
    """Remove a project. By default this also deletes its books, vector
    db, and topic checklist; pass ?delete_files=false to only remove it
    from the project list and keep the files on disk."""
    require_subject(subject_slug_value)
    try:
        projects_module.delete_project(subject_slug_value, delete_files=delete_files)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"deleted": subject_slug_value, "delete_files": delete_files}


@router.post("/{subject_slug_value}/upload")
async def upload_subject_files(subject_slug_value: str, files: list[UploadFile] = File(...)):
    """Upload one or more PDFs straight into this project's Books/ folder.
    This does NOT trigger ingestion by itself -- call
    POST /subjects/{slug}/ingest afterward (the frontend does this
    automatically) so a person can upload several batches before paying
    the embedding cost once."""
    subject = require_subject(subject_slug_value)
    books_dir = subject_books_dir(subject)
    books_dir.mkdir(parents=True, exist_ok=True)

    saved, skipped = [], []
    for f in files:
        filename = os.path.basename(f.filename or "")
        if not filename:
            continue
        if not filename.lower().endswith(".pdf"):
            skipped.append(filename)
            continue
        dest = books_dir / filename
        contents = await f.read()
        with open(dest, "wb") as out:
            out.write(contents)
        saved.append(filename)

    return {"subject": subject, "saved": saved, "skipped_non_pdf": skipped}


# --------------------------------------------------------------------------
# Background ingestion jobs -- see app.core.deps for why this is a
# background thread + polling instead of one blocking request.
# --------------------------------------------------------------------------
@router.post("/ingest_all")
def subjects_ingest_all():
    """Kick off a background job that ingests every subject folder under
    Books/ in sequence. Returns immediately -- poll /subjects/ingest_all/status
    for progress. This can legitimately take hours for a large library, so
    it must not be a single blocking HTTP request."""
    return start_ingest_job("__all__", lambda cb: ingest_all_subjects(progress_cb=cb))


@router.get("/ingest_all/status")
def subjects_ingest_all_status():
    return ingest_job_status("__all__")


@router.post("/{subject_slug_value}/ingest")
def subject_ingest(subject_slug_value: str, req: IngestFilesRequest = IngestFilesRequest()):
    """Kick off a background job that ingests one subject. Returns
    immediately -- poll /subjects/{slug}/ingest/status for progress.
    Pass {"files": ["some.pdf"]} in the body to index just that file (or
    files) instead of every pending file in the project."""
    subject = require_subject(subject_slug_value)
    only_files = set(req.files) if req.files else None
    return start_ingest_job(
        subject_slug_value,
        lambda cb: ingest_subject(subject, progress_cb=cb, only_files=only_files),
    )


@router.get("/{subject_slug_value}/ingest/status")
def subject_ingest_status(subject_slug_value: str):
    require_subject(subject_slug_value)
    return ingest_job_status(subject_slug_value)


@router.get("/{subject_slug_value}/status")
def subject_status_endpoint(subject_slug_value: str):
    subject = require_subject(subject_slug_value)
    return subject_status(subject)


# --------------------------------------------------------------------------
# Topic checklist
# --------------------------------------------------------------------------
@router.get("/{subject_slug_value}/topics")
def subject_topics(subject_slug_value: str):
    """The checklist: every unique topic found across this subject's books,
    with its done/undone state."""
    subject = require_subject(subject_slug_value)
    return {
        "subject": subject,
        "topics": topics_module.get_checklist(subject),
        "progress": topics_module.progress_summary(subject),
    }


@router.post("/{subject_slug_value}/topics/toggle")
def subject_topics_toggle(subject_slug_value: str, req: TopicToggleRequest):
    subject = require_subject(subject_slug_value)
    try:
        checklist = topics_module.set_topic_done(subject, req.topic, req.done)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {
        "subject": subject,
        "topics": checklist,
        "progress": topics_module.progress_summary(subject),
    }


# --------------------------------------------------------------------------
# Introduction: a compiled summary of what this subject's books actually
# cover, for someone who hasn't read them -- see introduction.py.
# --------------------------------------------------------------------------
@router.get("/{subject_slug_value}/introduction")
def subject_introduction_endpoint(subject_slug_value: str):
    subject = require_subject(subject_slug_value)
    return introduction_module.get_introduction(subject)


@router.post("/{subject_slug_value}/introduction/regenerate")
def subject_introduction_regenerate_endpoint(subject_slug_value: str):
    subject = require_subject(subject_slug_value)
    return introduction_module.get_introduction(subject, force=True)
