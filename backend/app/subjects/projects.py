"""Dynamic project (subject) registry.

Previously the list of subjects a person could study was a hardcoded
Python list in config.py (SUBJECTS = ["Python", "Algorithms", ...]) --
adding a new subject meant editing source code and restarting the
server. This module replaces that with a small JSON-backed registry
(data/projects.json) so subjects can be created, renamed, and deleted
from the UI at runtime, the same way you'd create a project in a chat
app and drop files into it.

Everything downstream (chroma dir, topics checklist path, Books/<slug>
folder) still keys off the same subject_slug() as before -- this module
only owns the *list* of what subjects exist, not how they're stored.
"""
import json
import shutil
import threading
from datetime import datetime, timezone

from app.core.config import (
    PROJECTS_REGISTRY_PATH,
    ensure_data_dirs,
    subject_slug,
    subject_books_dir,
    subject_chroma_dir,
    subject_topics_path,
    subject_introduction_path,
)

_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> list[dict]:
    ensure_data_dirs()
    if not PROJECTS_REGISTRY_PATH.exists():
        return []
    try:
        with open(PROJECTS_REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save(projects: list[dict]) -> None:
    ensure_data_dirs()
    tmp = PROJECTS_REGISTRY_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(projects, f, indent=2)
    tmp.replace(PROJECTS_REGISTRY_PATH)


def list_projects() -> list[dict]:
    """Every project, oldest first (stable, predictable ordering)."""
    return sorted(_load(), key=lambda p: p.get("created_at", ""))


def list_project_names() -> list[str]:
    return [p["name"] for p in list_projects()]


def get_project(slug: str) -> dict | None:
    for p in _load():
        if p["slug"] == slug:
            return p
    return None


def project_exists(slug: str) -> bool:
    return get_project(slug) is not None


def create_project(name: str, description: str = "") -> dict:
    name = (name or "").strip()
    if not name:
        raise ValueError("Project name cannot be empty")
    if len(name) > 80:
        raise ValueError("Project name is too long (max 80 characters)")

    slug = subject_slug(name)
    if not slug:
        raise ValueError("Project name must contain at least one letter or number")

    with _LOCK:
        projects = _load()
        if any(p["slug"] == slug for p in projects):
            raise ValueError(f"A project named '{name}' already exists")

        project = {
            "name": name,
            "slug": slug,
            "description": description.strip(),
            "created_at": _now(),
        }
        projects.append(project)
        _save(projects)

    # Create the folder the person will upload books into.
    subject_books_dir(name).mkdir(parents=True, exist_ok=True)
    return project


def delete_project(slug: str, delete_files: bool = True) -> None:
    """Remove a project from the registry, and optionally delete its
    books, vector db, and topic checklist too. `delete_files=False` lets
    a person remove a project from the list without losing their PDFs."""
    with _LOCK:
        projects = _load()
        match = next((p for p in projects if p["slug"] == slug), None)
        if not match:
            raise KeyError(f"No project with slug '{slug}'")
        remaining = [p for p in projects if p["slug"] != slug]
        _save(remaining)

    if delete_files:
        name = match["name"]
        for path in (subject_books_dir(name), subject_chroma_dir(name)):
            shutil.rmtree(path, ignore_errors=True)
        topics_path = subject_topics_path(name)
        topics_path.unlink(missing_ok=True)
        subject_introduction_path(name).unlink(missing_ok=True)

# Deliberately no rename_project(): subject_books_dir/subject_chroma_dir/
# subject_topics_path all derive their on-disk path by re-slugifying the
# *current* display name (see config.py), so changing the stored name
# would silently orphan the existing books/vector-db/checklist under the
# old slug. Renaming safely would mean migrating those directories too --
# not worth the risk for a first pass. Delete and recreate instead.
