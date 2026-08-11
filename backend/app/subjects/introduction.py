"""Subject introduction: a compiled summary of what a subject's books
actually cover, for someone who hasn't read them.

Unlike per-topic explanations (grounded in retrieval for one narrow
question), this is a single, one-time, cheap LLM call per subject: given
the full topic checklist (already in the books' own document order -- see
topics.get_checklist) plus each top-level topic's subtopics, ask for a
short natural-language overview of the subject as a whole and how its
topics relate to each other. Cached to disk (subject_introduction_path)
since the input rarely changes between ingests, with a "regenerate" escape
hatch from the UI, and invalidated automatically by ingest.py whenever the
book library actually changes.

This intentionally mirrors the old roadmap feature's caching/validation
shape (one cheap call, cached, regenerate button) but answers a different
question: not "what order should I study this in" but "what is this
subject even about, and how do its pieces fit together" -- the kind of
thing a back-cover blurb or a good introduction chapter would tell you.
"""
import json
import re

from app.core.config import EXPLAINER_MODEL, OLLAMA_NUM_GPU, subject_introduction_path
from app.core.ollama_client import call_model, OllamaError
from app.core.logger import get_logger
from app.subjects import topics as topics_module

log = get_logger("introduction")

INTRODUCTION_NUM_CTX = 8192

_SYSTEM_PROMPT = (
    "You are Qwen 3, writing the introduction section for a student who is "
    "about to study a subject using their own book library, but hasn't read "
    "any of it yet. You'll be given the exact list of topics already "
    "extracted from their books (each with its subtopics, for context), in "
    "the books' own chapter order. Write a compiled summary of what this "
    "subject actually covers and how its topics relate to and build on "
    "each other -- the way a good introduction chapter or back-cover blurb "
    "would, not a table of contents restated as prose.\n\n"
    "Return ONLY a JSON object, nothing else before or after it, in exactly "
    "this shape:\n"
    '{"summary": "3-6 natural paragraphs (write them as one string with '
    '\\n\\n between paragraphs) introducing the subject as a whole: what it '
    'is, why it matters, and the overall shape of what these books cover.", '
    '"themes": [{"title": "short theme name, 2-5 words", "description": '
    '"1-3 sentences on this theme and how the topics within it connect to '
    'each other and to the rest of the subject", "topics": ["<exact topic '
    'name copied from the given list>", ...]}]}\n\n'
    "Hard rules: every string inside \"topics\" must be copied EXACTLY, "
    "character-for-character, from the topic list you were given -- never "
    "reworded, shortened, or invented. Only use the TOP-LEVEL topic names, "
    "never a subtopic name. Group topics into a small number of natural "
    "themes -- as many as genuinely fit, usually somewhere between 2 and 6 "
    "-- reflecting how the subject actually breaks down conceptually, which "
    "may or may not match the books' own chapter order. Every top-level "
    "topic from the given list must end up in exactly one theme -- don't "
    "drop any, don't duplicate any. Write \"summary\" and each theme's "
    "\"description\" as warm, natural prose, like a knowledgeable mentor "
    "actually talking to the student -- not a clinical checklist, not a "
    "restatement of the rules above, and never mention 'the books' index' "
    "or that this was auto-generated."
)


def _extract_json_object(raw: str) -> dict | None:
    """Defensive JSON parse: strips <think> blocks and code fences, then
    grabs the outermost {...} if the model added any stray text around it."""
    text = raw or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```\s*$", "", text)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _normalize(name: str) -> str:
    return " ".join((name or "").lower().split())


def _topic_payload(t: dict) -> dict:
    return {"name": t["name"], "subtopics": t.get("subtopics", [])}


def _validate_and_reconcile(parsed: dict, real_topics: list[dict]) -> dict:
    """Guards against the two ways this can go wrong: the model inventing a
    topic name that isn't real, or silently dropping a real one. Matching
    is whitespace/case-insensitive so trivial model rewording still counts,
    but the OUTPUT always uses the checklist's real name and subtopics,
    never anything the model made up."""
    by_norm = {_normalize(t["name"]): t for t in real_topics}
    used_norms = set()

    themes_out = []
    for theme in parsed.get("themes") or []:
        title = str(theme.get("title") or "").strip()
        description = str(theme.get("description") or "").strip()
        topic_objs = []
        for raw_name in theme.get("topics") or []:
            match = by_norm.get(_normalize(str(raw_name)))
            if not match or _normalize(match["name"]) in used_norms:
                continue  # hallucinated name, or a duplicate -- drop it
            used_norms.add(_normalize(match["name"]))
            topic_objs.append(_topic_payload(match))
        if title and topic_objs:
            themes_out.append({"title": title, "description": description, "topics": topic_objs})

    # Anything the model dropped still needs a home, so nothing silently
    # vanishes from the introduction relative to the real checklist.
    leftovers = [t for t in real_topics if _normalize(t["name"]) not in used_norms]
    if leftovers:
        themes_out.append({
            "title": "Also covered",
            "description": "Everything else indexed from your books that didn't fit neatly into a theme above.",
            "topics": [_topic_payload(t) for t in leftovers],
        })

    summary = str(parsed.get("summary") or "").strip()
    return {"summary": summary, "themes": themes_out}


def _load_cached(subject: str) -> dict | None:
    path = subject_introduction_path(subject)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _save_cached(subject: str, introduction: dict) -> None:
    path = subject_introduction_path(subject)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(introduction, f, indent=2)


def invalidate_introduction(subject: str) -> None:
    """Called after re-ingestion so a stale introduction isn't served once
    the book library has actually changed."""
    subject_introduction_path(subject).unlink(missing_ok=True)


def get_introduction(subject: str, force: bool = False) -> dict:
    real_topics = topics_module.get_checklist(subject)
    if not real_topics:
        return {"summary": "", "themes": [], "empty": True}

    if not force:
        cached = _load_cached(subject)
        if cached is not None:
            # Re-sync subtopics (they may have changed, or this cache
            # predates subtopics being tracked at all) without re-calling
            # the model.
            real_by_norm = {_normalize(t["name"]): t for t in real_topics}
            for theme in cached.get("themes", []):
                for t in theme.get("topics", []):
                    real = real_by_norm.get(_normalize(t["name"]))
                    if real:
                        t["subtopics"] = real.get("subtopics", [])
            return cached

    topic_payload = [
        {"name": t["name"], "subtopics": t.get("subtopics", [])} for t in real_topics
    ]
    user_content = f"Subject: {subject}\n\nTopics, in book order:\n" + json.dumps(topic_payload, indent=2)

    try:
        raw = call_model(
            model=EXPLAINER_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.4,
            num_ctx=INTRODUCTION_NUM_CTX,
            num_gpu=OLLAMA_NUM_GPU,
            think=False,
            timeout=180,
        )
    except OllamaError as e:
        log.warning(f"introduction generation failed for subject {subject} ({e}), falling back to a plain topic list")
        raw = None

    parsed = _extract_json_object(raw) if raw else None
    if not parsed or not parsed.get("themes"):
        # Fallback: still a usable introduction (one theme, book order)
        # rather than an error, if the model call failed or returned
        # garbage.
        introduction = {
            "summary": (
                f"Here's every topic pulled from your books for {subject}, in the order your "
                "books cover it. A full compiled summary couldn't be generated right now -- "
                "try Regenerate once the model is available."
            ),
            "themes": [{
                "title": "Your books, in order",
                "description": "",
                "topics": [_topic_payload(t) for t in real_topics],
            }],
        }
    else:
        introduction = _validate_and_reconcile(parsed, real_topics)

    _save_cached(subject, introduction)
    return introduction
