"""Retrieve relevant chunks for a question, either from one subject's own
vector db (Python, DSA, OS, ...) or from the workspace (your own project
code) collection."""
import time

from app.core.config import EMBED_MODEL, RETRIEVAL_TOP_K
from app.core.ollama_client import embed_text
from app.core.chroma_client import get_collection, get_subject_collection
from app.core.logger import get_logger

log = get_logger("retrieval")


def retrieve(
    query: str,
    top_k: int = RETRIEVAL_TOP_K,
    subject: str | None = None,
    collection_name: str = "workspace",
) -> list[dict]:
    """Pass `subject` (e.g. "Python", "DSA") to search that subject's own
    vector db. Omit it to search a shared collection by name (currently
    only "workspace" exists)."""
    if not query or not query.strip():
        return []

    t0 = time.perf_counter()
    collection = get_subject_collection(subject) if subject else get_collection(collection_name)
    count = collection.count()
    t1 = time.perf_counter()
    if count == 0:
        return []

    query_embedding = embed_text(EMBED_MODEL, query)
    t2 = time.perf_counter()
    if not query_embedding:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
    )
    t3 = time.perf_counter()

    # embed_text() logs its own internal (Ollama-side) timing breakdown
    # separately -- this line isolates the two things retrieval.py itself
    # is responsible for: getting the collection handle open (t1-t0, should
    # be near-zero after the first call since clients are cached) and the
    # actual ChromaDB ANN vector search (t3-t2, should be well under 100ms
    # for a collection this size -- if this number is large, the vector
    # index itself is the bottleneck, not Ollama or the model).
    log.info(
        f"[timing] retrieve(subject={subject}): collection_open={t1 - t0:.3f}s | "
        f"embed_query={t2 - t1:.3f}s | chroma_query={t3 - t2:.3f}s | "
        f"total={t3 - t0:.3f}s ({count} vectors in collection, top_k={top_k})"
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    out = []
    for doc, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        out.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "distance": dist,
                "page_numbers": meta.get("page_numbers", ""),
                "headings": meta.get("headings", ""),
            }
        )
    return out
