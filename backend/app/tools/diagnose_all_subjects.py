"""Bird's-eye view across every subject: for each one, shows how many books
it has, how many raw topic candidates were extracted in total, and the
final merged checklist size -- so you can spot which subjects look off
(suspiciously low or high) in one shot, before drilling into any single
book's raw headings with diagnose_raw_headings.py.

Usage:
    python diagnose_all_subjects.py

Reads only the manifest.json / topics.json files already on disk -- no
re-parsing, no LLM calls, fast and safe to run any time.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from app.core.config import subject_chroma_dir, subject_topics_path
from app.subjects import projects as projects
def main():
    print(f"{'Subject':<25} {'Books':>6} {'Raw candidates':>15} {'Final topics':>13}")
    print("-" * 62)

    for subject in projects.list_project_names():
        manifest_path = subject_chroma_dir(subject) / "manifest.json"
        if not manifest_path.exists():
            print(f"{subject:<25} {'-- not ingested yet --':>50}")
            continue

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        num_books = len(manifest)
        raw_total = sum(len(info.get("topics") or []) for info in manifest.values())

        topics_path = subject_topics_path(subject)
        final_count = 0
        if topics_path.exists():
            data = json.loads(topics_path.read_text(encoding="utf-8"))
            final_count = len(data.get("topics", {}))

        flag = ""
        if num_books > 0 and final_count > 0 and final_count / num_books < 2:
            flag = "  <-- suspiciously few topics per book, check this one"
        elif num_books > 0 and raw_total > 0 and final_count / raw_total < 0.1:
            flag = "  <-- heavy collapse, check this one"

        print(f"{subject:<25} {num_books:>6} {raw_total:>15} {final_count:>13}{flag}")


if __name__ == "__main__":
    main()
