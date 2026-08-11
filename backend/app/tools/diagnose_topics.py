"""One-off diagnostic: run this from your backend/ folder (same place you'd
run `uvicorn main:app`) to see exactly why a subject's topic count is high.

Usage:
    python diagnose_topics.py "Code Practices"

Prints, per book in the subject:
  - how many candidate topics it contributed (before cross-book merging)
  - the topics themselves, so you can eyeball whether they're real concepts
    or individual practice-problem titles

Then prints the final merged checklist size, so you can see how much (or
how little) cross-book deduping actually collapsed.

This only reads the manifest.json OpenDataLoader/topics.py already wrote
during ingestion -- it does NOT re-run ingestion or call Ollama, so it's
fast and safe to run any time.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.core.config import subject_chroma_dir, subject_topics_path, subject_from_slug, SUBJECTS, subject_slug


def main():
    if len(sys.argv) < 2:
        print("Usage: python diagnose_topics.py \"<Subject Name>\"")
        print(f"Known subjects: {', '.join(SUBJECTS)}")
        sys.exit(1)

    subject = sys.argv[1]
    if subject not in SUBJECTS:
        # allow passing a slug too
        resolved = subject_from_slug(subject_slug(subject))
        if resolved:
            subject = resolved
        else:
            print(f"Unknown subject '{subject}'. Known subjects: {', '.join(SUBJECTS)}")
            sys.exit(1)

    manifest_path = subject_chroma_dir(subject) / "manifest.json"
    if not manifest_path.exists():
        print(f"No manifest found at {manifest_path} -- has this subject been ingested yet?")
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    print(f"=== Per-book candidate topics for '{subject}' ===\n")
    counts = []
    for rel_key, info in manifest.items():
        book_topics = info.get("topics") or []
        counts.append((rel_key, len(book_topics)))

    counts.sort(key=lambda pair: pair[1], reverse=True)
    total_candidates = sum(c for _, c in counts)

    for rel_key, n in counts:
        flag = "  <-- outlier, check this one" if n > 30 else ""
        print(f"{n:4d}  {rel_key}{flag}")

    print(f"\nTotal raw candidates across all books (before cross-book merge): {total_candidates}")

    topics_path = subject_topics_path(subject)
    if topics_path.exists():
        data = json.loads(topics_path.read_text(encoding="utf-8"))
        final_count = len(data.get("topics", {}))
        print(f"Final merged checklist size: {final_count}")
        print(f"Collapse ratio: {final_count}/{total_candidates} "
              f"({100 * final_count / total_candidates:.0f}% survived merging)" if total_candidates else "")

    # Print the actual topic list for whichever book has the most candidates,
    # so you can see the actual heading text pattern (e.g. is it
    # "12. Two Sum" / "Problem 12: Two Sum" / something else?).
    if counts:
        worst_book, worst_n = counts[0]
        print(f"\n=== Sample: all {worst_n} candidate topics from '{worst_book}' ===\n")
        for t in manifest[worst_book].get("topics", []):
            print(f"  - {t}")


if __name__ == "__main__":
    main()
