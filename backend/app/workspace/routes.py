from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.ollama_client import OllamaError
from app.workspace import workspace

router = APIRouter(prefix="/workspace", tags=["workspace"])


class WorkspaceSetRequest(BaseModel):
    path: str


@router.post("/set")
def workspace_set(req: WorkspaceSetRequest):
    try:
        return workspace.set_workspace_root(req.path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/ingest")
def workspace_ingest():
    try:
        return workspace.ingest_workspace()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.get("/status")
def workspace_status_endpoint():
    return workspace.workspace_status()
