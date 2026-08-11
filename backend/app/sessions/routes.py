from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from app.core import memory_db
from app.core import settings as settings_module
from app.core.deps import require_session
from app.export.pdf_export import export_session_pdf

router = APIRouter(tags=["sessions"])


class NewSessionRequest(BaseModel):
    title: str = "Untitled session"


class SettingsRequest(BaseModel):
    explanation_style: str | None = None


@router.post("/session")
def create_session(req: NewSessionRequest):
    session_id = memory_db.create_session(req.title)
    return {"session_id": session_id, "title": req.title}


@router.get("/sessions")
def list_sessions():
    return memory_db.list_sessions()


@router.get("/session/{session_id}/messages")
def get_messages(session_id: int, mode: str | None = None):
    require_session(session_id)
    return memory_db.get_messages(session_id, mode=mode)


@router.get("/settings")
def get_settings_endpoint():
    return settings_module.get_settings()


@router.post("/settings")
def update_settings_endpoint(req: SettingsRequest):
    return settings_module.update_settings(explanation_style=req.explanation_style)


@router.get("/session/{session_id}/export")
def export_pdf(session_id: int, mode: str | None = None):
    session = require_session(session_id)
    messages = memory_db.get_messages(session_id, mode=mode)
    if not messages:
        raise HTTPException(status_code=400, detail="No messages found for this mode to export.")
    pdf_bytes = export_session_pdf(session["title"], messages)
    filename = f"study_notes_{mode.replace(':', '_') if mode else 'session'}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
