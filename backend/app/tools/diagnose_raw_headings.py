"""Dump the RAW OpenDataLoader elements for one book, straight from the
cached ODL JSON (no re-parsing, no LLM calls) -- so we can see exactly what
topics.py is working with instead of guessing from filtered output.

Usage:
    python diagnose_raw_headings.py "Code Practices" "Countineri, Maximiliano..."

The second argument only needs to be a substring of the book's filename (as
shown in diagnose_topics.py's output) -- it'll match the first cached .json
whose stem contains it, case-insensitively.

Prints, for every element OpenDataLoader tagged as type=='heading' (in
document order):
  - its 'type', 'heading level', and font size
  - its content
plus, separately, the first 15 elements of ANY type (heading, paragraph,
title, etc.) so we can see whether a chapter-opener title is being tagged
as something other than 'heading' entirely.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from app.core.config import subject_odl_dir, subject_from_slug, SUBJECTS, subject_slug


def main():
    if len(sys.argv) < 3:
        print('Usage: python diagnose_raw_headings.py "<Subject Name>" "<book filename substring>"')
        sys.exit(1)

    subject, needle = sys.argv[1], sys.argv[2].lower()
    if subject not in SUBJECTS:
        resolved = subject_from_slug(subject_slug(subject))
        if resolved:
            subject = resolved
        else:
            print(f"Unknown subject '{subject}'. Known subjects: {', '.join(SUBJECTS)}")
            sys.exit(1)

    odl_dir = subject_odl_dir(subject)
    matches = [p for p in odl_dir.glob("*.json") if needle in p.stem.lower()]
    if not matches:
        print(f"No cached ODL json in {odl_dir} matching '{needle}'.")
        print(f"Available: {[p.name for p in odl_dir.glob('*.json')]}")
        sys.exit(1)

    doc = json.loads(matches[0].read_text(encoding="utf-8"))
    kids = doc.get("kids", [])

    print(f"=== First 20 elements of ANY type (document order) from {matches[0].name} ===\n")
    for el in kids[:20]:
        print(f"  type={el.get('type')!r:12} level={el.get('heading level')!r} "
              f"font={el.get('font size')!r}  content={(el.get('content') or '')[:70]!r}")

    print(f"\n=== ALL elements with type=='heading' (document order, {sum(1 for k in kids if k.get('type')=='heading')} total) ===\n")
    for el in kids:
        if el.get("type") == "heading":
            print(f"  level={el.get('heading level')!r}  font={el.get('font size')!r}  "
                  f"content={(el.get('content') or '')[:70]!r}")

    print("\n=== Distinct 'type' values seen anywhere in this doc (in case chapter titles use a different type) ===")
    print(sorted({el.get("type") for el in kids}))


if __name__ == "__main__":
    main()
