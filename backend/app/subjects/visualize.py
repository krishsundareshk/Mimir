"""Terminal visualization for the ingestion/topic pipeline.

Prints the actual shape of what's being produced -- chunk metadata, per-book
topic candidates, and the final merged checklist -- straight into the
backend terminal while ingestion runs, so you can see the
real data instead of only finding out something's off after the fact in the
UI.

Uses `rich` for nicely formatted tables/trees if it's installed; falls back
to plain indented prints otherwise so this never becomes the reason
ingestion breaks.
"""
try:
    from rich.console import Console
    from rich.table import Table
    from rich.tree import Tree
    _console = Console()
    _RICH = True
except ImportError:
    _console = None
    _RICH = False


def _rule(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def print_book_chunks(rel_key: str, chunks: list[dict], max_rows: int = 15) -> None:
    """Show what chunk_pdf() actually produced for one book: heading path,
    page range, and a text preview per chunk -- the exact data format that
    gets embedded and stored in Chroma."""
    if not chunks:
        return

    if not _RICH:
        _rule(f"CHUNKS: {rel_key} ({len(chunks)} total)")
        for i, c in enumerate(chunks[:max_rows]):
            preview = c["text"][:80].replace("\n", " ")
            print(
                f"  [{i:>4}] pages={c['page_numbers'] or '-':<10} "
                f"headings={(c['headings'] or '(none)')[:50]:<50} {preview}..."
            )
        if len(chunks) > max_rows:
            print(f"  ... {len(chunks) - max_rows} more chunk(s)")
        return

    table = Table(title=f"Chunks -- {rel_key} ({len(chunks)} total)", expand=True, show_lines=False)
    table.add_column("#", style="dim", width=5)
    table.add_column("Pages", width=10)
    table.add_column("Heading Path", style="cyan", overflow="fold")
    table.add_column("Preview", style="white", overflow="fold")
    for i, c in enumerate(chunks[:max_rows]):
        preview = c["text"][:70].replace("\n", " ")
        if len(c["text"]) > 70:
            preview += "..."
        table.add_row(str(i), c["page_numbers"] or "-", c["headings"] or "(none)", preview)
    if len(chunks) > max_rows:
        table.add_row("...", "", f"[dim]{len(chunks) - max_rows} more chunk(s) not shown[/dim]", "")
    _console.print(table)


def print_book_topics(rel_key: str, topics: list[dict]) -> None:
    """Show the candidate topics (and their subtopics, if any) pulled from
    this book's headings, before any cross-book merging happens. Each
    entry is {"name": str, "subtopics": list[str]} -- see
    extract_topic_hierarchy_from_headings."""
    total_subtopics = sum(len(t.get("subtopics") or []) for t in topics)
    if not _RICH:
        _rule(f"TOPICS (per-book candidates): {rel_key} ({len(topics)}, {total_subtopics} subtopic(s))")
        for t in topics:
            print(f"  - {t['name']}")
            for sub in t.get("subtopics") or []:
                print(f"      - {sub}")
        return

    tree = Tree(f"[bold]{rel_key}[/bold] -- {len(topics)} candidate topic(s), {total_subtopics} subtopic(s)")
    for t in topics:
        branch = tree.add(t["name"])
        for sub in t.get("subtopics") or []:
            branch.add(f"[dim]{sub}[/dim]")
    _console.print(tree)


def print_subject_topics_merged(subject: str, topics: list[dict]) -> None:
    """Show the final, cross-book, deduplicated topic checklist (with
    subtopics) for a subject -- the actual output of merge_subject_topics()."""
    total_subtopics = sum(len(t.get("subtopics") or []) for t in topics)
    if not _RICH:
        _rule(f"MERGED CHECKLIST: {subject} ({len(topics)} topic(s), {total_subtopics} subtopic(s))")
        for i, t in enumerate(topics, 1):
            print(f"  {i:>3}. {t['name']}")
            for sub in t.get("subtopics") or []:
                print(f"        - {sub}")
        return

    tree = Tree(f"[bold]{subject}[/bold] -- Final Merged Checklist ({len(topics)} topic(s), {total_subtopics} subtopic(s))")
    for i, t in enumerate(topics, 1):
        branch = tree.add(f"[bold green]{i}. {t['name']}[/bold green]")
        for sub in t.get("subtopics") or []:
            branch.add(f"[dim]{sub}[/dim]")
    _console.print(tree)



