from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core import memory_db
from app.core.config import RETRIEVAL_TOP_K, subject_slug
from app.core.deps import require_session, require_subject, source_note
from app.core.ollama_client import OllamaError
from app.chat.retrieval import retrieve
from app.chat.orchestrator import (
    run_teaching_turn,
    generate_code,
    teach_code,
    explain_concept,
    explain_topic_concepts,
    explain_topic_followup,
    run_leetcode_turn,
    generate_leetcode_solutions,
    teach_leetcode,
    run_subject_turn,
    looks_like_code_request,
    _format_context,
)

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    session_id: int
    question: str
    mode_hint: str = "auto"  # "auto" | "code" | "concept"


class CodegenRequest(BaseModel):
    session_id: int
    question: str
    include_workspace: bool = False


class TeachRequest(BaseModel):
    session_id: int
    question: str
    code: str
    include_workspace: bool = False
    mode: str = "code"


class ConceptRequest(BaseModel):
    session_id: int
    question: str
    include_workspace: bool = False
    mode: str = "concept"


class LeetCodeRequest(BaseModel):
    session_id: int
    problem: str


class LeetCodeTeachRequest(BaseModel):
    session_id: int
    problem: str
    brute_code: str
    optimized_code: str


class SubjectChatRequest(BaseModel):
    session_id: int
    question: str
    mode_hint: str = "auto"  # "auto" | "code" | "concept"


class TopicExplainRequest(BaseModel):
    session_id: int
    topic: str


class TopicFollowupRequest(BaseModel):
    session_id: int
    topic: str
    question: str


def _combined_context(question: str, include_workspace: bool):
    chunks = (
        retrieve(question, top_k=RETRIEVAL_TOP_K, collection_name="workspace")
        if include_workspace
        else []
    )
    return _format_context(chunks), chunks


# --------------------------------------------------------------------------
# Code Help / Project Mentor -- single-call convenience endpoints
# (kept for simplicity; the frontend uses the progressive /codegen + /teach
# or /concept endpoints below so you can SEE each sequential step complete)
# --------------------------------------------------------------------------
@router.post("/chat")
def chat(req: ChatRequest):
    require_session(req.session_id)
    try:
        card = run_teaching_turn(req.question, include_workspace=False, mode_hint=req.mode_hint)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    memory_db.add_message(req.session_id, req.question, card, mode="code")
    return card


@router.post("/project/chat")
def project_chat(req: ChatRequest):
    require_session(req.session_id)
    try:
        card = run_teaching_turn(req.question, include_workspace=True, mode_hint=req.mode_hint)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    memory_db.add_message(req.session_id, req.question, card, mode="project")
    return card


# --------------------------------------------------------------------------
# Progressive endpoints: each model call is its own round trip, so the UI
# can show Qwen's code the moment it's ready, then DeepSeek's lesson --
# instead of one long black-box wait with no visible progress.
# --------------------------------------------------------------------------
@router.post("/codegen")
def codegen(req: CodegenRequest):
    require_session(req.session_id)
    context, _ = _combined_context(req.question, req.include_workspace)
    try:
        code = generate_code(req.question, context)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return {"code": code}


@router.post("/teach")
def teach(req: TeachRequest):
    require_session(req.session_id)
    context, chunks = _combined_context(req.question, req.include_workspace)
    try:
        card = teach_code(req.question, req.code, context)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    if not card.get("sources") and chunks:
        card["sources"] = [{"source": c["source"], "note": source_note(c, "retrieved as relevant context")} for c in chunks]
    card["detected_mode"] = "code"
    memory_db.add_message(req.session_id, req.question, card, mode=req.mode)
    return card


@router.post("/concept")
def concept(req: ConceptRequest):
    require_session(req.session_id)
    context, chunks = _combined_context(req.question, req.include_workspace)
    try:
        card = explain_concept(req.question, context)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    if not card.get("sources") and chunks:
        card["sources"] = [{"source": c["source"], "note": source_note(c, "retrieved as relevant context")} for c in chunks]
    card["detected_mode"] = "concept"
    memory_db.add_message(req.session_id, req.question, card, mode=req.mode)
    return card


@router.post("/route")
def route(req: CodegenRequest):
    """Tells the frontend whether this question needs Qwen or DeepSeek-alone,
    so it knows which progressive path to take."""
    return {"use_code": looks_like_code_request(req.question)}


# --------------------------------------------------------------------------
# LeetCode -- both single-call and progressive
# --------------------------------------------------------------------------
@router.post("/leetcode")
def leetcode(req: LeetCodeRequest):
    require_session(req.session_id)
    try:
        card = run_leetcode_turn(req.problem)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    memory_db.add_message(req.session_id, req.problem, card, mode="leetcode")
    return card


@router.post("/leetcode/codegen")
def leetcode_codegen(req: LeetCodeRequest):
    require_session(req.session_id)
    # LeetCode is code-help (Qwen generates, DeepSeek explains), not subject
    # explainer -- it intentionally does not touch the book library. See
    # orchestrator.run_subject_turn / prompts.py for the same rule.
    try:
        brute_code, optimized_code = generate_leetcode_solutions(req.problem)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return {"brute_code": brute_code, "optimized_code": optimized_code}


@router.post("/leetcode/teach")
def leetcode_teach(req: LeetCodeTeachRequest):
    require_session(req.session_id)
    try:
        card = teach_leetcode(req.problem, req.brute_code, req.optimized_code)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    memory_db.add_message(req.session_id, req.problem, card, mode="leetcode")
    return card


# --------------------------------------------------------------------------
# Per-subject chat, grounded in that subject's own book library
# --------------------------------------------------------------------------
@router.post("/subjects/{subject_slug_value}/chat")
def subject_chat(subject_slug_value: str, req: SubjectChatRequest):
    """Ask a question about this subject, grounded in that subject's own
    vector db (its books only)."""
    subject = require_subject(subject_slug_value)
    require_session(req.session_id)
    try:
        card = run_subject_turn(subject, req.question, mode_hint=req.mode_hint)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))
    memory_db.add_message(req.session_id, req.question, card, mode=f"subject:{subject_slug(subject)}")
    return card


@router.post("/subjects/{subject_slug_value}/explain_topic")
def explain_topic_endpoint(subject_slug_value: str, req: TopicExplainRequest):
    subject = require_subject(subject_slug_value)
    require_session(req.session_id)
    if not req.topic or not req.topic.strip():
        raise HTTPException(status_code=400, detail="Topic name cannot be empty")

    chunks = retrieve(req.topic, top_k=RETRIEVAL_TOP_K, subject=subject)
    context = _format_context(chunks)

    try:
        card = explain_topic_concepts(req.topic, context, subject=subject)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))

    card["detected_mode"] = "concept"
    card["subject"] = subject
    if not card.get("sources") and chunks:
        card["sources"] = [
            {"source": c["source"], "note": source_note(c, "retrieved from database matching topic")} for c in chunks
        ]

    memory_db.add_message(req.session_id, f"Explain topic: {req.topic}", card, mode=f"subject:{subject_slug(subject)}:{req.topic}")
    return card


@router.post("/subjects/{subject_slug_value}/followup")
def topic_followup_endpoint(subject_slug_value: str, req: TopicFollowupRequest):
    subject = require_subject(subject_slug_value)
    require_session(req.session_id)
    if not req.topic or not req.topic.strip():
        raise HTTPException(status_code=400, detail="Topic name cannot be empty")

    mode_str = f"subject:{subject_slug(subject)}:{req.topic}"
    history_messages = memory_db.get_messages(req.session_id, mode=mode_str)

    chat_history = []
    for msg in history_messages:
        chat_history.append({"role": "user", "content": msg["question"]})
        md_text = msg["card"].get("text") or msg["card"].get("concept") or msg["card"].get("what_is_it") or ""
        chat_history.append({"role": "assistant", "content": md_text})

    chunks = retrieve(req.topic, top_k=RETRIEVAL_TOP_K, subject=subject)
    context = _format_context(chunks)

    try:
        card = explain_topic_followup(req.topic, req.question, chat_history, context, subject=subject)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e))

    card["detected_mode"] = "concept"
    card["subject"] = subject
    if not card.get("sources") and chunks:
        card["sources"] = [
            {"source": c["source"], "note": source_note(c, "retrieved from database matching topic")} for c in chunks
        ]

    memory_db.add_message(req.session_id, req.question, card, mode=mode_str)
    return card
