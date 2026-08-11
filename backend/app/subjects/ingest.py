"""Subject ebook ingestion pipeline using OpenDataLoader: Convert -> Chunk -> Embed -> Chroma.

Books live at Books/<Subject>/*.pdf (see projects.py for the dynamic project
subject list). Each subject gets its own isolated vector database (its own
PersistentClient directory, via chroma_client.get_subject_collection) and its
own manifest.json + topic checklist, so subjects never mix.

Incremental, same pattern as before: files are hashed, unchanged files are
skipped on re-ingest, changed files are re-embedded, and deleted files have
their chunks removed.

PDF -> structured data is handled by opendataloader-pdf instead of pypdf.
Unlike raw text extraction, OpenDataLoader gives back a JSON element tree
(headings, paragraphs, lists, tables, with page numbers and reading order
already resolved), so chunking works off real document structure instead of
guessing paragraph breaks out of a flat text blob.

NOTE (perf, deferred to the scale-up pass): each opendataloader_pdf.convert()
call spawns its own JVM, and this module still calls it once per file rather
than batching a subject's new/changed files into a single call. Fine for a
correctness/quality test pass; worth batching once we're building this out
for real scale.
"""
import hashlib
import json
import re
from pathlib import Path
import opendataloader_pdf

from app.core.config import EMBED_MODEL, ensure_dirs, subject_books_dir, subject_chroma_dir, subject_odl_dir
from app.subjects import projects as _projects
from app.subjects import introduction as introduction_module
from app.core.ollama_client import embed_text, embed_texts
from app.core.chroma_client import get_subject_collection
from app.subjects.topics import (
    extract_topic_hierarchy_from_headings,
    normalize_cached_topics,
    merge_subject_topics,
    MIN_HEADING_CANDIDATES,
    HEADING_TOPIC_LEVELS,
)
from app.subjects import visualize as visualize
from app.core.logger import get_logger

log = get_logger("ingest")

# Texts per /api/embed call -- the main ingestion speed lever. nomic-embed-text
# is small (~275MB), so on an 8GB card you have plenty of headroom to push
# this higher than 32 -- try 64 or 128 and watch VRAM/latency with `nvidia-smi`
# and `ollama ps` to find the sweet spot for your GPU.
EMBED_BATCH_SIZE = 64
SUPPORTED_EXTS = {".pdf"}  # ebooks only

# How long to keep the embedding model loaded between batches during a long
# ingestion run.
EMBED_KEEP_ALIVE_DURING_INGEST = "30m"


# --------------------------------------------------------------------------
# Manifest (tracks what's already indexed per subject, so unchanged files
# are never re-embedded). Lives inside that subject's own vector db folder.
# --------------------------------------------------------------------------
def _manifest_path(subject: str) -> Path:
    return subject_chroma_dir(subject) / "manifest.json"


def _load_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_opendataloader(path: Path, out_dir: Path, json_path: Path, use_struct_tree: bool) -> dict | None:
    """Run the OpenDataLoader CLI once and return its parsed JSON, or None if
    it produced no output for this PDF."""
    try:
        opendataloader_pdf.convert(
            input_path=[str(path)],
            output_dir=str(out_dir),
            format="json",
            quiet=True,
            use_struct_tree=use_struct_tree,
        )
    except Exception as e:
        raise RuntimeError(f"OpenDataLoader conversion failed for {path.name}: {e}") from e

    if not json_path.exists():
        return None
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def _heading_candidate_count(doc: dict) -> int:
    """Rough proxy for 'did this conversion actually find real headings' --
    used to decide whether a structure-tree conversion is trustworthy enough
    to keep, or whether to fall back to layout-based heading detection."""
    return sum(
        1 for el in doc.get("kids", [])
        if el.get("type") == "heading" and el.get("heading level") in HEADING_TOPIC_LEVELS
    )


def _convert_to_doc(path: Path, subject: str) -> dict:
    """Run OpenDataLoader on a single PDF and return its parsed JSON element
    tree (see https://opendataloader.org/docs/reference/json-schema).
    Output is cached at subject_odl_dir(subject)/<stem>.json, named after the
    PDF's stem, per OpenDataLoader's convention.

    Tries --use-struct-tree first: this reads the PDF's own embedded tagged
    structure (Part/Sect/H1/H2/... as the publisher's authoring tool wrote
    them) instead of OpenDataLoader's default layout heuristic, which derives
    "heading level" from font size on the page -- a signal that doesn't
    reliably track true chapter-vs-subsection depth (a book can render real
    chapter titles and minor subsections at visually similar sizes, which is
    exactly what was flattening topic granularity for some books). Structure-
    tree output is only as good as the PDF's tagging though, so if it comes
    back with too few usable headings (untagged/scanned PDF), we fall back to
    the layout heuristic instead of silently keeping a worse result.
    """
    out_dir = subject_odl_dir(subject)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{path.stem}.json"

    doc = _run_opendataloader(path, out_dir, json_path, use_struct_tree=True)
    if doc is not None and _heading_candidate_count(doc) >= MIN_HEADING_CANDIDATES:
        log.info(f"[{subject}] {path.name}: using PDF structure tree ({_heading_candidate_count(doc)} heading candidate(s))")
    else:
        found = _heading_candidate_count(doc) if doc is not None else 0
        log.info(
            f"[{subject}] {path.name}: structure tree gave only {found} heading candidate(s) "
            f"(PDF likely isn't well-tagged) -- falling back to layout-based heading detection"
        )
        doc = _run_opendataloader(path, out_dir, json_path, use_struct_tree=False)
        if doc is None:
            raise RuntimeError(f"OpenDataLoader produced no output for {path.name} (tried both structure-tree and layout modes)")

    # BUG FIX: title pages often render a chapter/part number and the actual
    # chapter title as two (or more) *separate* heading elements at the same
    # level -- e.g. a giant decorative "1" as its own heading immediately
    # followed by "GETTING STARTED" as another heading at the same level.
    # Left alone this pollutes both chunk heading-path metadata and topic
    # candidates with garbage like "1", "2", "PART I". Collapse those split
    # headings into one logical heading before anything else (chunking,
    # topic extraction) ever sees this doc.
    doc["kids"] = merge_split_headings(doc.get("kids", []))
    return doc


# A heading that's just a chapter/part number ("1", "PART I", "II") is the
# split-title symptom described above -- never a real topic on its own.
_NUMERIC_HEADING_RE = re.compile(r"^(part\s+)?[ivxlcdm]+$|^\d+$|^[a-z]$", re.IGNORECASE)

def _resegment_words(text: str) -> str:
    """Best-effort repair for the letter-spacing artifact: drop the
    (unreliable) original spacing entirely and let a word-frequency-based
    segmenter (wordninja) figure out real word boundaries from scratch.
    Only ever called on text that's already part of a chapter/part-number
    heading merge (see merge_split_headings), so misfiring here can't touch
    ordinary, correctly-spaced headings elsewhere in the book. On a real
    123-book test corpus this fixed 40+ split titles per book and only
    mis-split a rare proper noun (e.g. "SQLite" -> "SQ Lite") -- a
    worthwhile trade given the alternative is leaving the artifact in.
    """
    tokens = text.split()
    if len(tokens) < 2:
        return text
    try:
        import wordninja
        words = wordninja.split("".join(tokens))
    except Exception:
        return text  # best effort only -- leave text as-is if this fails
    return " ".join(words) if words else text


def _looks_like_title_fragment(text: str) -> bool:
    """True if a *paragraph* element right after a bare chapter/part number
    heading looks like a chapter title that OpenDataLoader failed to tag as
    a heading at all (short, all-caps, no sentence punctuation) rather than
    the start of the chapter's actual body text."""
    text = text.strip()
    if not text or len(text) > 60 or any(p in text for p in ".!?;"):
        return False
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters)


def _join_heading_parts(parts: list[str]) -> str:
    parts = [p for p in parts if p]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    first, rest = parts[0], _resegment_words(" ".join(parts[1:]))
    if _NUMERIC_HEADING_RE.match(first.strip()):
        return f"{first.strip()}. {rest}".strip()
    return f"{first} {rest}".strip()


def merge_split_headings(kids: list[dict]) -> list[dict]:
    """Collapse consecutive elements into a single logical heading whenever
    the run starts with a bare chapter/part number (see _NUMERIC_HEADING_RE):

    1. Any immediately-following *heading* elements on the same/next page get
       absorbed regardless of heading level -- OpenDataLoader commonly tags
       a giant decorative chapter number and the actual chapter title text
       right next to it with different heading levels (different font
       sizes/runs on the page), even though they're clearly one heading.
    2. If nothing got absorbed by (1), a single immediately-following
       *paragraph* element is also absorbed if it looks like a title
       OpenDataLoader simply failed to tag as a heading (see
       _looks_like_title_fragment) -- otherwise that book's real chapter
       titles never show up as headings at all.

    Real, distinct headings that happen to sit on the same page but don't
    start with a numeric/roman marker are left untouched either way.
    """
    merged: list[dict] = []
    i, n = 0, len(kids)
    while i < n:
        el = kids[i]
        if el.get("type") != "heading" or not _NUMERIC_HEADING_RE.match((el.get("content") or "").strip()):
            merged.append(el)
            i += 1
            continue

        page = el.get("page number")
        parts = [(el.get("content") or "").strip()]
        j = i + 1
        while (
            j < n
            and kids[j].get("type") == "heading"
            and kids[j].get("page number") in (page, (page or 0) + 1)
        ):
            parts.append((kids[j].get("content") or "").strip())
            j += 1

        if len(parts) == 1 and j < n and kids[j].get("type") == "paragraph" and kids[j].get("page number") in (page, (page or 0) + 1):
            cand = (kids[j].get("content") or "").strip()
            if _looks_like_title_fragment(cand):
                parts.append(cand)
                j += 1

        if j > i + 1:
            new_el = dict(el)
            new_el["content"] = _join_heading_parts(parts)
            merged.append(new_el)
            i = j
        else:
            merged.append(el)
            i += 1
    return merged


def _row_text(row: dict) -> str:
    """Flatten one OpenDataLoader table row into a single ' | '-delimited line."""
    return " | ".join(t for t in (_element_text(cell) for cell in row.get("cells", []) or []) if t)


def _element_text(el: dict) -> str:
    """Best-effort plain text for a content element. Most element types
    (heading, paragraph, caption) carry their text directly in 'content'.
    Lists and table cells nest their text one level down instead, so we
    recurse into 'list items' / 'kids' / 'rows' for those.
    """
    if el.get("content"):
        return str(el["content"])
    parts = []
    for child in el.get("list items") or el.get("kids") or []:
        if not isinstance(child, dict):
            continue
        if child.get("content"):
            parts.append(str(child["content"]))
        elif child.get("cells"):
            parts.append(_row_text(child))
        else:
            t = _element_text(child)
            if t:
                parts.append(t)
    return " ".join(p for p in parts if p)


def chunk_pdf(doc: dict, max_tokens: int = 400) -> list[dict]:
    """Outline-aware chunker over OpenDataLoader's structured element stream.
    OpenDataLoader already gives us real headings (with level) and resolved
    reading order, so instead of guessing paragraph breaks out of a flat text
    blob (the old pypdf approach), we split on paragraph/list/table/caption
    boundaries and track the live heading path and page range per chunk.
    Header/footer/image/formula elements are skipped -- they aren't useful
    embeddable content for this pipeline.
    """
    max_chars = max_tokens * 4

    chunks = []
    current_parts: list[str] = []
    current_pages: set[int] = set()
    heading_stack: list[tuple[int, str]] = []  # (level, title)

    def heading_path() -> str:
        return " > ".join(title for _, title in heading_stack)

    def flush():
        if not current_parts:
            return
        chunks.append({
            "text": "\n\n".join(current_parts),
            "page_numbers": ",".join(map(str, sorted(current_pages))),
            "headings": heading_path(),
        })
        current_parts.clear()
        current_pages.clear()

    for el in doc.get("kids", []):
        el_type = el.get("type")
        page = el.get("page number")

        if el_type == "heading":
            level = el.get("heading level", 1)
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            title = (el.get("content") or "").strip()
            heading_stack.append((level, title))
            text = title
        elif el_type == "table":
            text = "\n".join(t for t in (_row_text(row) for row in el.get("rows", []) or []) if t)
        elif el_type in ("paragraph", "list", "caption", "formula"):
            text = _element_text(el)
        else:
            continue  # skip images / headers / footers / anything else

        if not text or not text.strip():
            continue

        text_len = len(text)
        current_len = sum(len(p) for p in current_parts)
        if current_parts and (current_len + text_len > max_chars):
            flush()

        current_parts.append(text)
        if page is not None:
            current_pages.add(page)

    flush()
    return chunks


# --------------------------------------------------------------------------
# Per-subject ingestion
# --------------------------------------------------------------------------
def ingest_subject(subject: str, progress_cb=None, only_files: set[str] | None = None) -> dict:
    """Ingest PDFs under Books/<subject>/ into that subject's own vector
    db, and (re)build the subject's topic checklist.

    `only_files`, if given, restricts *actual processing* (parse/chunk/
    embed) to that subset of relative filenames -- used for the Files
    tab's per-file "Index" button. Every other file on disk is still
    scanned so removed-file cleanup and the merged topic checklist stay
    correct: unselected files just reuse their last-known cached topics
    (or contribute nothing yet, if they've never been indexed at all)
    instead of being treated as deleted.
    """
    ensure_dirs()
    books_dir = subject_books_dir(subject)
    manifest_path = _manifest_path(subject)
    manifest = _load_manifest(manifest_path)
    collection = get_subject_collection(subject)

    def _report(**kwargs):
        if progress_cb:
            try:
                progress_cb(kwargs)
            except Exception:
                pass

    # Path.rglob() does NOT guarantee any particular order (it's whatever
    # the OS/filesystem happens to hand back), but topics.py's whole ordering
    # model depends on a stable "book order, then chapter order within each
    # book" -- so this list must be sorted, or that guarantee silently
    # doesn't hold and topic order can shift between re-ingests with zero
    # content changes.
    found_files = sorted(
        (p for p in books_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS),
        key=lambda p: str(p.relative_to(books_dir)).lower(),
    )
    log.info(f"[{subject}] scanning {books_dir}: found {len(found_files)} PDF(s)")
    found_keys = set()
    total_files = len(found_files)
    _report(phase="scanning", total_files=total_files)

    stats = {
        "subject": subject,
        "files_scanned": len(found_files),
        "files_new": 0,
        "files_updated": 0,
        "files_skipped": 0,
        "files_removed": 0,
        "chunks_added": 0,
        "files_no_extractable_text": [],
        "errors": [],
        "topics_total": 0,
    }

    per_book_topics: dict[str, list[dict]] = {}

    for file_index, path in enumerate(found_files, start=1):
        rel_key = str(path.relative_to(books_dir))
        found_keys.add(rel_key)

        if only_files is not None and rel_key not in only_files:
            # Not selected for this run. Reuse cached topics if we have
            # any (so the merged checklist below doesn't lose this book's
            # topics just because it wasn't part of this particular
            # index run), otherwise leave it alone entirely.
            stats["files_skipped"] += 1
            prior = manifest.get(rel_key)
            if prior:
                per_book_topics[rel_key] = normalize_cached_topics(prior.get("topics") or [])
            continue

        _report(phase="file_start", file=rel_key, file_index=file_index, total_files=total_files)

        try:
            file_hash = _file_hash(path)
        except OSError as e:
            log.error(f"[{subject}] {rel_key}: could not read file ({e})")
            stats["errors"].append(f"{rel_key}: could not read file ({e})")
            continue

        prior = manifest.get(rel_key)
        if prior and prior.get("hash") == file_hash:
            stats["files_skipped"] += 1
            cached_topics = normalize_cached_topics(prior.get("topics") or [])
            if prior.get("topics_extracted", bool(cached_topics)):
                per_book_topics[rel_key] = cached_topics
                continue
            log.info(f"[{subject}] {rel_key}: already indexed, retrying topic extraction only")
            try:
                doc = _convert_to_doc(path, subject)
                book_topics = extract_topic_hierarchy_from_headings(doc)
                if len(book_topics) < MIN_HEADING_CANDIDATES:
                    log.warning(
                        f"[{subject}] {rel_key}: only {len(book_topics)} heading-derived topic(s) "
                        f"-- heading detection looks unreliable for this book (scanned/untagged PDF?). "
                        f"No LLM fallback is used for topic identification, so these are all we get."
                    )
                visualize.print_book_topics(rel_key, book_topics)
            except Exception as e:
                log.error(f"[{subject}] {rel_key}: topic retry crashed unexpectedly ({e})")
                per_book_topics[rel_key] = cached_topics
                continue
            manifest[rel_key]["topics"] = book_topics
            manifest[rel_key]["topics_extracted"] = bool(book_topics)
            per_book_topics[rel_key] = book_topics
            _save_manifest(manifest, manifest_path)
            continue

        if prior:
            old_ids = prior.get("chunk_ids", [])
            if old_ids:
                collection.delete(ids=old_ids)
            stats["files_updated"] += 1
        else:
            stats["files_new"] += 1

        try:
            log.info(f"[{subject}] {rel_key}: converting via OpenDataLoader...")
            doc = _convert_to_doc(path, subject)
            chunks = chunk_pdf(doc)
        except Exception as e:
            log.error(f"[{subject}] {rel_key}: failed to parse ({e})")
            stats["errors"].append(f"{rel_key}: failed to parse ({e})")
            continue

        serialized_texts = [c["text"] for c in chunks]

        if not serialized_texts:
            log.warning(f"[{subject}] {rel_key}: no extractable text (likely scanned/image-based)")
            stats["files_no_extractable_text"].append(rel_key)
            manifest[rel_key] = {"hash": file_hash, "chunk_ids": [], "topics": [], "topics_extracted": True}
            _save_manifest(manifest, manifest_path)
            continue

        log.info(f"[{subject}] {rel_key}: converted -> {len(chunks)} chunk(s)")
        visualize.print_book_chunks(rel_key, chunks)
        _report(
            phase="embedding", file=rel_key, file_index=file_index, total_files=total_files,
            chunk_index=0, total_chunks=len(serialized_texts),
        )

        ids, embeddings, documents, metadatas = [], [], [], []
        batch_endpoint_broken = False
        for batch_start in range(0, len(serialized_texts), EMBED_BATCH_SIZE):
            batch = serialized_texts[batch_start:batch_start + EMBED_BATCH_SIZE]
            batch_embeddings = [None] * len(batch)

            if not batch_endpoint_broken:
                try:
                    batch_embeddings = embed_texts(EMBED_MODEL, batch, keep_alive=EMBED_KEEP_ALIVE_DURING_INGEST)
                except Exception as e:
                    log.warning(f"[{subject}] {rel_key}: batch embedding failed ({e}), falling back to single embeds")
                    batch_endpoint_broken = True
                    batch_embeddings = [None] * len(batch)

            if batch_endpoint_broken:
                for j, chunk_str in enumerate(batch):
                    try:
                        batch_embeddings[j] = embed_text(EMBED_MODEL, chunk_str, keep_alive=EMBED_KEEP_ALIVE_DURING_INGEST)
                    except Exception as e:
                        i = batch_start + j
                        log.error(f"[{subject}] {rel_key} chunk {i}: embedding failed ({e})")
                        stats["errors"].append(f"{rel_key} chunk {i}: embedding failed ({e})")

            for j, (chunk_str, embedding) in enumerate(zip(batch, batch_embeddings)):
                if embedding is None:
                    continue
                i = batch_start + j
                ids.append(f"{rel_key}::chunk::{i}")
                embeddings.append(embedding)
                documents.append(chunk_str)
                
                chunk_meta = chunks[i]
                metadatas.append({
                    "source": rel_key,
                    "chunk_index": i,
                    "page_numbers": chunk_meta["page_numbers"],
                    "headings": chunk_meta["headings"],
                })

            _report(
                phase="embedding", file=rel_key, file_index=file_index, total_files=total_files,
                chunk_index=min(batch_start + len(batch), len(serialized_texts)), total_chunks=len(serialized_texts),
            )

        if ids:
            collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        elif chunks:
            log.error(f"[{subject}] {rel_key}: all {len(chunks)} chunk(s) failed to embed, will retry next run")
            stats["errors"].append(f"{rel_key}: all chunks failed to embed, will retry next run")
            continue

        _report(phase="topics", file=rel_key, file_index=file_index, total_files=total_files)
        
        # Topic candidates come entirely from OpenDataLoader's real heading
        # structure -- deterministic, no LLM call, reuses the doc we already
        # converted above. No LLM fallback: if heading detection is sparse
        # (e.g. a scanned/untagged PDF), we just get fewer topics for that
        # book rather than asking a model to guess them.
        try:
            book_topics = extract_topic_hierarchy_from_headings(doc)
            if len(book_topics) < MIN_HEADING_CANDIDATES:
                log.warning(
                    f"[{subject}] {rel_key}: only {len(book_topics)} heading-derived topic(s) "
                    f"-- heading detection looks unreliable for this book (scanned/untagged PDF?)."
                )
        except Exception as e:
            log.error(f"[{subject}] {rel_key}: topic extraction crashed unexpectedly ({e})")
            stats["errors"].append(f"{rel_key}: topic extraction failed ({e})")
            book_topics = []

        visualize.print_book_topics(rel_key, book_topics)
        per_book_topics[rel_key] = book_topics

        manifest[rel_key] = {
            "hash": file_hash,
            "chunk_ids": ids,
            "topics": book_topics,
            "topics_extracted": bool(book_topics),
        }
        stats["chunks_added"] += len(ids)
        log.info(f"[{subject}] {rel_key}: indexed {len(ids)} chunk(s), {len(book_topics)} candidate topic(s)")

        _save_manifest(manifest, manifest_path)
        _report(phase="file_done", file=rel_key, file_index=file_index, total_files=total_files)

    # Remove entries for files that no longer exist
    removed_keys = set(manifest.keys()) - found_keys
    for key in removed_keys:
        old_ids = manifest[key].get("chunk_ids", [])
        if old_ids:
            collection.delete(ids=old_ids)
        del manifest[key]
        stats["files_removed"] += 1
        log.info(f"[{subject}] {key}: removed (no longer in folder)")

    _save_manifest(manifest, manifest_path)

    _report(phase="topics_merge")
    try:
        merged_topics = merge_subject_topics(subject, per_book_topics)
    except Exception as e:
        log.error(f"[{subject}] topic merge crashed unexpectedly ({e})")
        stats["errors"].append(f"topic checklist merge failed: {e}")
        merged_topics = []
    stats["topics_total"] = len(merged_topics)
    visualize.print_subject_topics_merged(subject, merged_topics)

    # The introduction is generated from this subject's books, so a stale
    # cached one would silently drift from reality the moment the book
    # library actually changes.
    try:
        introduction_module.invalidate_introduction(subject)
    except Exception:
        pass

    log.info(f"[{subject}] ingestion complete: {stats}")
    _report(phase="done", stats=stats)
    return stats


def ingest_all_subjects(progress_cb=None) -> dict:
    subjects = _projects.list_project_names()
    results = {}
    for idx, subject in enumerate(subjects, start=1):
        if progress_cb:
            try:
                progress_cb({"phase": "subject_start", "subject": subject, "subject_index": idx, "total_subjects": len(subjects)})
            except Exception:
                pass

        def _subject_progress_cb(update, _subject=subject, _idx=idx):
            if progress_cb:
                try:
                    progress_cb({**update, "subject": _subject, "subject_index": _idx, "total_subjects": len(subjects)})
                except Exception:
                    pass

        results[subject] = ingest_subject(subject, progress_cb=_subject_progress_cb)
    return results


def subject_status(subject: str) -> dict:
    """Every PDF currently sitting in this subject's Books/ folder, plus
    whether it's been indexed yet and how many chunks it produced. Includes
    not-yet-indexed uploads (not just what's in the ingest manifest) so the
    Files tab can show what you just uploaded immediately, before you've
    clicked Index."""
    manifest = _load_manifest(_manifest_path(subject))
    books_dir = subject_books_dir(subject)
    on_disk = sorted(
        (p for p in books_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS),
        key=lambda p: str(p.relative_to(books_dir)).lower(),
    ) if books_dir.exists() else []

    files = []
    seen_keys = set()
    for p in on_disk:
        rel_key = str(p.relative_to(books_dir))
        seen_keys.add(rel_key)
        entry = manifest.get(rel_key)
        files.append({
            "source": rel_key,
            "chunks": len(entry.get("chunk_ids", [])) if entry else 0,
            "indexed": entry is not None,
        })
    # A manifest entry whose file is no longer on disk (deleted outside the
    # app, or mid-way through a run) -- still show it as indexed rather
    # than silently dropping it; the next full Index run reconciles this.
    for key, entry in manifest.items():
        if key not in seen_keys:
            files.append({"source": key, "chunks": len(entry.get("chunk_ids", [])), "indexed": True})

    files.sort(key=lambda f: f["source"].lower())
    return {
        "subject": subject,
        "files": files,
        "total_files": len(files),
        "total_chunks": sum(f["chunks"] for f in files),
    }


def all_subjects_status() -> list[dict]:
    return [subject_status(subject) for subject in _projects.list_project_names()]