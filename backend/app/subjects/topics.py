"""Per-subject topic checklists.

Candidate topics come from OpenDataLoader's real heading elements
(deterministic -- see extract_topics_from_headings), with regex-based
front-matter/appendix filtering (skip title page / praise / TOC / "who
this book is for" / "Appendix A: ..." noise) instead of asking a model to
judge relevance. Every book's candidate list is then merged across books:
embedding-based near-duplicate clustering first (fast, no LLM), followed
by ONE bounded LLM validation pass over what's left (_merge_candidates) --
a small, fast, non-reasoning model call that catches near-duplicates the
embedding threshold missed (different-enough vocabulary that cosine
similarity didn't catch it) and drops any non-concept that slipped past
the deterministic filters. The embedding-clustering stage uses DBSCAN
(cosine distance, min_samples=1) rather than a greedy order-dependent
pass, so near-dupes cluster by transitive similarity regardless of what
order candidates happen to arrive in, and each cluster's representative
is its medoid rather than whichever variant showed up first in the book. That call is explicitly told to preserve input
order, and _reorder_to_match re-imposes it afterward regardless of what
order the model actually returns -- so topic ORDER stays fully
deterministic (book order, then chapter order within each book) even
though topic VALIDATION uses an LLM. There's no separate "pedagogical
sort" pass; asking a model to resequence an already-merged list by
difficulty tends to regroup by topic style (e.g. pulling a book's own
end-of-book project chapters away from its earlier chapters) rather than
respecting the books' actual structure, which document order already
does better for free. The checklist is persisted as JSON so ticking a
topic off survives re-ingestion -- re-running ingestion only adds
newly-discovered topics (appended in their document-structure position),
it never resets your progress or reorders what's already there.
"""
import difflib
import json
import re
from pathlib import Path

import math
import numpy as np
from sklearn.cluster import DBSCAN

from app.core.config import subject_topics_path, ensure_dirs
from app.core.ollama_client import call_model, embed_texts, OllamaError
from app.core.config import QWEN_MODEL, EMBED_MODEL
from app.core.logger import get_logger

log = get_logger("topics")

TOPIC_EXTRACTION_NUM_CTX = 8192  # override Ollama's default 4096 -- our prompt + sample can exceed it
MAX_CANDIDATE_TOPICS_FOR_MERGE = 400  # safety cap before the dedupe pass

# Embedding-based near-duplicate clustering -- the ENTIRE cross-book merge
# step now, no LLM cleanup call after it. Two candidate topic strings whose
# embeddings have cosine similarity >= this threshold are treated as the
# same topic (e.g. "Big-O Notation" vs "Time Complexity (Big O)"). For a
# subject with 5+ books you can easily end up with 300-400 raw candidates;
# this collapses them in milliseconds using the embedding model we already
# call constantly elsewhere, with no reasoning-model bottleneck at all.
# Kept fairly high on purpose: exact-wording near-dupes ("Functions as
# Objects" vs "Functions as First-Class Objects") comfortably clear this,
# while genuinely distinct-but-related topics ("Lists" vs "Data
# Structures") shouldn't -- the LLM validation pass below is what catches
# near-dupes with different-enough vocabulary that they land under this
# threshold, so this stage doesn't need to gamble on a lower number.
TOPIC_DEDUPE_SIMILARITY_THRESHOLD = 0.90

# Below this many candidates left after embedding dedupe, skip the LLM
# validation pass entirely -- not enough left to be worth a model call, and
# a tiny list is easy enough to eyeball-check as clean already.
SKIP_LLM_CLEANUP_BELOW = 15

# Safety net for the LLM validation pass (see _merge_candidates): a small
# non-reasoning model cleaning up a long list can silently drop entries it
# was unsure how to merge, rather than merging them -- observed in
# practice as "Lists", "Dictionaries", "Data Structures" and several other
# near-dupe variants all vanishing instead of collapsing into ONE
# survivor. If the model's output shrinks the list by more than this
# fraction, that's treated as a sign the model over-consolidated rather
# than cleaned up, and its output is discarded in favor of the
# (deterministic, safe-by-construction) embedding-deduped list.
MAX_VALIDATION_SHRINK_RATIO = 0.35

_VALIDATE_SYSTEM_PROMPT = """You are cleaning up a topic checklist for a study \
app. You will receive a list of candidate topic names collected from \
several different books on the same subject, given in the order they \
appear in those books (earlier items are earlier in the books). \
Deterministic filtering has already removed most front-matter, exercises, \
and case studies, but a few things can still slip through: near-duplicates \
across books that don't share enough vocabulary to catch automatically \
(e.g. "Functions as Objects" and "Functions as First-Class Objects" are \
the same concept), and the occasional non-concept that isn't a real topic \
(e.g. "Getting Help", "Answers to the Practice Problems", a stray glossary \
or appendix label). Your job has exactly two parts:
1. Merge genuine near-duplicates into ONE entry, using a clear, standard, \
student-friendly name.
2. Drop anything that isn't a real, teachable concept.
Do NOT merge topics that are genuinely different just because they sound \
similar (e.g. "Lists" and "Dictionaries" are both data structures but are \
NOT the same topic -- keep them separate). Do NOT fold several SPECIFIC \
concepts into one BROADER umbrella entry, even if that broader entry is \
also in the input -- e.g. if the input contains "Data Structures" AND \
also "Lists", "Introducing Lists", "Dictionaries", "An Array of \
Sequences", that is FIVE input variants describing (at most) TWO or THREE \
real, separately-checkable topics ("Lists"/"Sequences" and \
"Dictionaries"), not one. Collapsing all of them into just "Data \
Structures" throws away exactly the specific, checkable items a student \
needs -- keep the specific topics as their own entries, and only use the \
broader term if nothing more specific was given for that concept. When in \
doubt about whether two things are the same concept, keep BOTH rather \
than risk losing one -- a checklist with one extra near-duplicate is a \
far smaller problem than a checklist missing "Lists" or "Dictionaries" \
entirely. Do NOT invent new topics that weren't in the input. IMPORTANT: \
keep your output in the same relative order as the input list wherever \
possible -- you are cleaning this list, not resequencing it. Return ONLY \
a JSON array of strings, no markdown \
fences, no commentary."""

# --------------------------------------------------------------------------
# Heading-based candidate extraction (no LLM call, ever).
#
# OpenDataLoader gives every book's real heading elements with an actual
# heading level -- the author already told us what each section is called,
# which is a more accurate topic source than sampling body text and asking a
# model to guess.
# --------------------------------------------------------------------------

# Fallback only, used when a heading has no font-size info at all (rare) --
# see extract_topics_from_headings. Level 1 (chapter titles) are often too
# broad alone, so level 2 (typical section headings) is included too; level
# 3+ tends to be sub-sub-section noise. The primary signal is font-size
# tiering (_font_size_tiers), which doesn't depend on this fixed level map.
HEADING_TOPIC_LEVELS = {1, 2}

# Generic/structural heading text that shows up in almost every technical
# book but isn't itself a topic. Filtered out before anything reaches the
# merge step -- a lookup, not something worth an LLM call.
GENERIC_HEADING_STOPLIST = {
    "introduction", "summary", "conclusion", "overview", "preface",
    "contents", "table of contents", "index", "appendix", "acknowledgments",
    "acknowledgements", "about the author", "foreword", "glossary",
    "glossary of terms", "terms and definitions", "colophon", "dedication",
    "revision history", "revision history for the first edition",
    "praise for this book",
    "bibliography", "references", "exercises", "review questions",
    "try it yourself", "further reading", "notes", "chapter summary",
    "key takeaways", "what you'll learn", "what you learned",
    "getting help", "answers to the practice problems",
    "answers to practice problems", "answer key",
}

# Headings that are worked examples, case studies, exercises, or similar
# hands-on asides rather than genuine concepts -- these are real headings in
# the book, but not things that belong on a student's topic checklist.
# Textbooks overwhelmingly prefix this style of heading with one of these
# words followed immediately by a colon/dash (e.g. "Case Study: Building a
# Web Scraper", "Exercise 4.2: FizzBuzz", "Project: Build a To-Do App") --
# BUT the prefix words themselves are also common, legitimate first words of
# real topic titles ("Project Management", "Lab Techniques in Molecular
# Biology", "Quiz Design Patterns", "Example-Based Learning Theory"). A bare
# `startswith` on the whole heading can't tell those apart and was silently
# dropping real topics. The fix: only treat it as a generic aside if the
# prefix is followed by nothing but an optional exercise number and then a
# colon/dash right away (see GENERIC_HEADING_PREFIX_RE below) -- that
# `label:` shape is what actually marks "this heading is an aside", not the
# word itself.
GENERIC_HEADING_PREFIXES = (
    "case study", "example", "worked example", "sample problem",
    "exercise", "practice problem", "problem", "quiz", "challenge",
    "try it yourself", "review question", "hands-on", "hands on",
    "workshop", "walkthrough", "lab", "project", "quick check",
    "self-check", "self check", "check your understanding",
    "putting it all together", "in practice", "real-world example",
    "real world example",
)

# Matches e.g. "Exercise 4.2:", "Project:", "Lab 2 - Titration Basics", but
# NOT "Project Management:" (a real word, not a numbering token, between the
# prefix and the colon) and NOT "Example-Based Learning" or
# "Challenge-Response Authentication" (a dash glued directly onto the prefix
# with no surrounding space is a hyphenated compound word, not a label
# separator -- the dash branch below requires whitespace on both sides of
# it specifically to rule those out).
_PREFIX_ALTERNATION = "|".join(re.escape(p) for p in GENERIC_HEADING_PREFIXES)
GENERIC_HEADING_PREFIX_RE = re.compile(
    rf"^(?:{_PREFIX_ALTERNATION})(?:\s*[\d.]+)?\s*:\s*"
    rf"|^(?:{_PREFIX_ALTERNATION})(?:\s+[\d.]+)?\s+(?:--|-|\u2013|\u2014)\s+",
    re.IGNORECASE,
)

# A heading whose text marks the real start of a chapter/part -- "1. Getting
# Started", "Chapter 3: Foo", "Part II. Projects" (including the ones
# ingest.merge_split_headings() reassembles from a split number+title pair).
# Used to skip front matter (title page, praise, TOC, "who this book is
# for", ...) up front, since without an LLM cleanup pass nothing else is
# around to filter that noise back out later.
CHAPTER_START_RE = re.compile(r"^(chapter\s+)?\d+[.:)]|^part\s+[ivxlcdm]+\b", re.IGNORECASE)

# A book's front matter should end early -- if the FIRST heading matching
# CHAPTER_START_RE doesn't show up until past this fraction of the book's
# headings, that's more likely a fluke (a stray "Part II" heading inside an
# appendix, or a book that numbers chapters inconsistently, e.g. spelling
# out "Chapter One:" for its first few real chapters in a style
# CHAPTER_START_RE doesn't catch) than genuine evidence the front matter
# just ends there. Trusting a late match anyway would silently skip every
# real topic before it as "front matter". See _has_reliable_chapter_markers.
FRONT_MATTER_MARKER_MAX_POSITION_RATIO = 0.5

# A leading "1. " / "1.1 " / "Chapter 3: " / "Part II. " / "Appendix A: " /
# "A. " label, stripped off a heading before it's stored as a topic name --
# useful for finding where the book's body starts, not worth keeping in a
# study checklist entry. The single-letter case ("A. Installing Packages")
# is deliberately narrow (requires a following space, not just any
# character) to avoid eating real text like "E.coli" -- it can still
# misfire on something like "E. Coli Reproduction" (a real heading that
# happens to look like an appendix label), but that's rare enough next to
# how consistently technical books use A./B./C. for appendices.
_LEADING_CHAPTER_LABEL_RE = re.compile(
    r"^(chapter\s+)?\d+(\.\d+)*[.:)]?\s*"
    r"|^part\s+[ivxlcdm]+[.:)]?\s*"
    r"|^appendix\s+[a-z]?[.:)]?\s*"
    r"|^[a-z][.:)]\s+",
    re.IGNORECASE,
)

# Below this many usable heading-derived candidates, a book's heading
# detection is more likely unreliable (scanned/untagged PDF) than the book
# genuinely having few sections. There's no LLM fallback for this anymore --
# it's just logged as a heads-up so you know why that book's checklist looks
# thin.
MIN_HEADING_CANDIDATES = 4


def _load(subject: str) -> dict:
    path = subject_topics_path(subject)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"topics": {}}  # name -> {"done": bool}


def _save(subject: str, data: dict) -> None:
    ensure_dirs()
    path = subject_topics_path(subject)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _parse_json_array(raw: str) -> list[str]:
    text = raw.strip()
    # Strip <think> traces / fences defensively, same spirit as orchestrator.
    if "<think>" in text.lower():
        end = text.lower().rfind("</think>")
        if end != -1:
            text = text[end + len("</think>"):].strip()
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(t).strip() for t in parsed if str(t).strip()]
    except (json.JSONDecodeError, ValueError):
        pass
    return []


def _cover_title_repeats(all_headings: list[dict], lookahead: int = 10, min_repeats: int = 2) -> set[str]:
    """Some books' cover/title pages render the book's own title 2-3 times
    in a row (once per element: cover graphic, half-title page, running
    header) before any real content starts -- and since it's usually the
    single largest font in the whole document, it otherwise survives every
    filter and becomes a bogus 'topic'. Detect any heading whose exact text
    repeats at least `min_repeats` times within the first `lookahead`
    headings of the book -- real chapter titles essentially never repeat
    verbatim that early. Returns the set of texts to drop everywhere in the
    document (a repeated cover title sometimes recurs again later as a
    running header)."""
    from collections import Counter
    early_texts = [(el.get("content") or "").strip() for el in all_headings[:lookahead]]
    counts = Counter(t for t in early_texts if t)
    return {t for t, c in counts.items() if c >= min_repeats}


def _has_reliable_chapter_markers(texts_in_order: list[str]) -> bool:
    """True only if a CHAPTER_START_RE match shows up within the first half
    of `texts_in_order` -- see FRONT_MATTER_MARKER_MAX_POSITION_RATIO for
    why a late-appearing match isn't trusted as a genuine front-matter
    boundary. Returns False (meaning: don't try to skip front matter at
    all, keep everything) both when there's no match anywhere and when the
    only match(es) come suspiciously late."""
    limit = len(texts_in_order) * FRONT_MATTER_MARKER_MAX_POSITION_RATIO
    for i, text in enumerate(texts_in_order):
        if CHAPTER_START_RE.match(text):
            return i <= limit
    return False


def _is_generic_heading(text: str) -> bool:
    normalized = _LEADING_CHAPTER_LABEL_RE.sub("", text.strip(), count=1).strip().lower()
    if normalized in GENERIC_HEADING_STOPLIST:
        return True
    if normalized in GENERIC_HEADING_PREFIXES:
        return True  # heading IS just the bare label, e.g. a section titled "Exercises"
    return bool(GENERIC_HEADING_PREFIX_RE.match(normalized))


def _normalize_topic_name(text: str) -> str:
    """Strip a leading chapter/part label ("1. ", "Chapter 3: ", "Part II. ")
    off a heading before it's stored as a topic name, and title-case any
    all-caps run (books often render chapter titles in shouty caps for
    display, e.g. "GETTING STARTED" -> "Getting Started")."""
    text = _LEADING_CHAPTER_LABEL_RE.sub("", text).strip()
    if not text:
        return text
    words = []
    for w in text.split():
        words.append(w.capitalize() if w.isupper() and len(w) > 1 else w)
    return " ".join(words)


def normalize_cached_topics(raw: list) -> list[dict]:
    """Manifests written before topic subtopics existed store 'topics' as a
    flat list[str]; current ones store list[{'name', 'subtopics'}]. This
    normalizes either shape to the current one, so an old manifest doesn't
    need an explicit migration step -- entries just come back with an
    empty subtopics list until the book is next re-ingested and real ones
    get extracted."""
    normalized: list[dict] = []
    for t in raw or []:
        if isinstance(t, dict):
            normalized.append({"name": t.get("name", ""), "subtopics": t.get("subtopics") or []})
        elif isinstance(t, str):
            normalized.append({"name": t, "subtopics": []})
    return normalized


def extract_topics_from_headings(doc: dict) -> list[str]:
    """Flat-name convenience wrapper over extract_topic_hierarchy_from_headings
    -- see that function's docstring for how topics (and subtopics) are
    actually derived. Kept around because most callers (cross-book merging,
    the embedding dedupe, the mind-map graph) only ever need topic NAMES;
    only ingestion needs the full name+subtopics structure."""
    return [entry["name"] for entry in extract_topic_hierarchy_from_headings(doc)]


def extract_topic_hierarchy_from_headings(doc: dict) -> list[dict]:
    """Pull candidate topics AND their subtopics directly from a book's
    OpenDataLoader elements -- deterministic, free, no LLM call, and none
    anywhere else in this pipeline either. Cross-book naming cleanup (e.g.
    "Big-O Notation" vs "Time Complexity (Big O)") still happens later in
    merge_subject_topics via embedding clustering; this step only decides
    which raw heading strings are worth feeding into that clustering at
    all, and how they nest.

    Returns a list of {"name": str, "subtopics": list[str]} dicts, e.g. for
    a "cookbook"-style reference: {"name": "Bloaters", "subtopics":
    ["Breaking Too Long Methods", "Reducing Excess Arguments", ...]}.
    Books thin enough that only one tier of headings exists at all get
    every entry back with an empty subtopics list, which is exactly
    equivalent to the old flat behavior.

    Four things drive most of the instability we were seeing:

    1. TOO MANY topics: a book with deeply nested sections can get several
       genuinely different visual sizes all lumped under a single fixed
       heading-level number, so filtering by level pulls in way more than
       the book's real top-level structure. Fixed here by re-deriving the
       hierarchy from actual font size (every element carries one) instead
       of the level number: cluster the distinct sizes used across the
       book's headings, and start with ONLY the single largest tier
       (typically chapter titles) rather than a fixed level set. Only widen
       to the next tier down if that's not enough (see _select_topic_tier).
       The tier immediately after whichever tier(s) became "topics" is what
       becomes "subtopics" here, rather than being silently discarded or
       flattened in as if it were a peer.

    2. TOO FEW / ZERO topics: some poorly-tagged PDFs never get a single
       element classified as type=='heading' at all, even though their
       titles still render at a visibly larger font than body text. See
       _synthetic_heading_candidates for the fallback that catches these
       using the same font-size field (this path returns a flat hierarchy
       with no subtopics, since there's no tier structure to nest from).

    3. STILL TOO MANY topics, even with font-size tiering: some
       professionally-typeset references (dense "cookbook"-style books --
       e.g. one heading per short, atomic recipe, grouped under category
       headings) use bold/color/spacing rather than an actual size jump to
       show hierarchy, so EVERY heading in the book renders at the exact
       same font size. Font-size tiering then collapses to one tier
       containing every heading -- both the ~20 real category-level topics
       AND the ~225 individual recipe titles under them -- with no way to
       tell them apart from size alone. When that happens (one flat tier,
       suspiciously many candidates) and OpenDataLoader's heading-level
       field DOES still distinguish category from recipe (even though size
       doesn't), we prefer that heading-level split instead of accepting
       the flat dump -- this is also where the category/recipe SUBTOPIC
       relationship for a book like the Clean Code Cookbook actually comes
       from. If heading-level doesn't discriminate either, there's no
       signal left to use, and we accept a flat (possibly very long) list
       rather than guess.

    4. A book's own title bleeding through as a bogus topic: cover pages
       commonly render the book's title 2-3 times in a row (cover graphic,
       half-title page, running header) before any real content starts,
       usually at the single largest font size in the whole document. See
       _cover_title_repeats.

    Skips front matter (title page, praise, TOC, "who this book is for",
    ...) by ignoring every heading up until the first one that looks like a
    real chapter/part start (see CHAPTER_START_RE) -- but only trusts that
    marker if it shows up within the first half of THE SPECIFIC TIER being
    evaluated (see _has_reliable_chapter_markers and _select_topic_tier's
    docstring for why it has to be per-tier, not computed once globally).
    """
    kids = doc.get("kids", [])
    all_headings = [el for el in kids if el.get("type") == "heading" and (el.get("content") or "").strip()]

    if not all_headings:
        return [{"name": n, "subtopics": []} for n in _synthetic_heading_candidates(kids)]

    cover_titles = _cover_title_repeats(all_headings)
    if cover_titles:
        all_headings = [
            el for el in all_headings
            if (el.get("content") or "").strip() not in cover_titles
        ]

    tiers = _font_size_tiers(all_headings)
    if not tiers:
        # No usable font-size info on any heading (rare) -- fall back to
        # trusting OpenDataLoader's own heading-level numbers instead.
        chosen_tiers = _heading_level_tiers(all_headings) or sorted(HEADING_TOPIC_LEVELS)
        tier_of = lambda el: el.get("heading level")
    else:
        chosen_tiers = tiers
        tier_of = lambda el: _round_font_size(el.get("font size"))

        # Font size gave exactly ONE tier -- no visual size distinction
        # between ANY headings in the whole book. If that lone tier's own
        # candidate count looks suspiciously large for a checklist, see if
        # OpenDataLoader's heading-level field discriminates where font
        # size couldn't, and use it only if it actually does better
        # (fewer, more chapter-like candidates).
        if len(tiers) == 1:
            probe_texts = [(el.get("content") or "").strip() for el in all_headings if tier_of(el) == tiers[0]]
            probe_candidates = _filter_and_normalize(probe_texts, _has_reliable_chapter_markers(probe_texts))
            if len(probe_candidates) > FONT_TIER_FLAT_SUSPICIOUS_COUNT:
                level_tiers = _heading_level_tiers(all_headings)
                if len(level_tiers) > 1:
                    level_tier_of = lambda el: el.get("heading level")
                    level_idx, level_candidates = _select_topic_tier(all_headings, level_tiers, level_tier_of)
                    if level_candidates and len(level_candidates) < len(probe_candidates):
                        log.info(
                            f"font size didn't discriminate heading hierarchy ({len(probe_candidates)} flat "
                            f"candidates) -- falling back to OpenDataLoader's heading-level field instead, "
                            f"which produced {len(level_candidates)}"
                        )
                        chosen_tiers, tier_of = level_tiers, level_tier_of

    topic_tier_index, candidates = _select_topic_tier(all_headings, chosen_tiers, tier_of)
    topic_tier_values = {chosen_tiers[topic_tier_index]}
    subtopic_tier_values = _select_subtopic_tier(all_headings, chosen_tiers, tier_of, topic_tier_index)
    return _build_hierarchy(all_headings, tier_of, topic_tier_values, subtopic_tier_values)


def _build_hierarchy(
    all_headings: list[dict], tier_of, topic_tier_values: set, subtopic_tier_values: set
) -> list[dict]:
    """Single stateful walk over all_headings in document order: applies
    the exact same front-matter-skip + generic-heading filtering as
    _filter_and_normalize to whichever headings are in `topic_tier_values`
    (these become checklist topics), and buckets any heading in
    `subtopic_tier_values` as a subtopic of whichever topic most recently
    preceded it. Headings in neither tier (recipe-internal "Problem" /
    "Solution" sub-sections, code blocks, running footers, ...) are
    ignored entirely -- this stays a two-level hierarchy (topic +
    subtopic), not an arbitrarily deep tree, since a checklist deeper than
    that stops being skimmable."""
    def norm(s: str) -> str:
        return " ".join(s.lower().split())

    topic_texts = [
        (el.get("content") or "").strip() for el in all_headings if tier_of(el) in topic_tier_values
    ]
    has_chapter_markers = _has_reliable_chapter_markers(topic_texts)

    hierarchy: list[dict] = []
    bucket_by_key: dict[str, dict] = {}
    current_bucket: dict | None = None
    seen_subtopic_keys: set[str] = set()
    body_started = not has_chapter_markers

    for el in all_headings:
        text = (el.get("content") or "").strip()
        if not text:
            continue
        tv = tier_of(el)

        if tv in topic_tier_values:
            if not body_started:
                if CHAPTER_START_RE.match(text):
                    body_started = True
                else:
                    continue  # still in front matter -- skip
            if _is_generic_heading(text):
                current_bucket = None  # don't attach stray subtopics to a filtered-out heading
                continue
            name = _normalize_topic_name(text)
            if not name:
                continue
            key = norm(name)
            if key in bucket_by_key:
                current_bucket = bucket_by_key[key]  # repeated heading (e.g. running header) -- reuse
                continue
            current_bucket = {"name": name, "subtopics": []}
            bucket_by_key[key] = current_bucket
            hierarchy.append(current_bucket)
            seen_subtopic_keys = set()

        elif tv in subtopic_tier_values:
            if not body_started or current_bucket is None or _is_generic_heading(text):
                continue
            sub_name = _normalize_topic_name(text)
            if not sub_name:
                continue
            skey = norm(sub_name)
            if skey in seen_subtopic_keys:
                continue
            seen_subtopic_keys.add(skey)
            current_bucket["subtopics"].append(sub_name)
        # else: neither tier -- ignore (recipe-internal sub-sections, code, footers, ...)

    return hierarchy


def _select_topic_tier(all_headings: list[dict], tiers: list, tier_of) -> tuple[int, list[str]]:
    """Evaluate each tier INDEPENDENTLY -- never cumulatively merged with
    coarser tiers above it -- for how many valid candidates it produces on
    its own, and return the index of the largest-font (coarsest, most
    chapter-like) tier whose own count already clears
    MIN_HEADING_CANDIDATES, along with its candidates.

    This is deliberately NOT a cumulative widen-and-merge. Merging several
    semantically different tiers together just because their COMBINED
    count crosses a threshold produces a meaningless blended bucket -- the
    concrete failure case that motivated this: a book with a lone cover-
    title heading, a lone back-cover-blurb heading, and a real-but-small
    3-entry "Part" grouping, sitting ABOVE a real ~15-entry "Chapter" tier.
    The old cumulative approach kept merging tiers top-down until the
    RUNNING TOTAL cleared 4, landing on {title, blurb, Part} as "topics"
    (2 + 3 = 5, over the threshold) and relegating the real chapters
    underneath to mere subtopics of whichever Part preceded them. Evaluating
    each tier on its own instead skips straight past the too-small title/
    blurb/Part tiers (1, 1, and 3 candidates respectively -- none clear 4
    alone) to the real Chapter tier (comfortably over 4 on its own).

    IMPORTANT: has_chapter_markers is recomputed FRESH for each tier's own
    text list, not passed in from some global scan of every heading in the
    book regardless of tier. A book can have a digit-prefixed numbering
    pattern show up in a completely unrelated tier (e.g. a Table-of-
    Contents page's own dotted-leader entries, which OpenDataLoader may tag
    as headings in their own right, distinct from the real in-body chapter
    titles) while its ACTUAL chapter-title tier has no digit prefix on any
    of its headings at all. Trusting a global "yes, chapter markers exist
    somewhere in this book" signal while filtering a tier that itself never
    contains one means front-matter-skip waits forever for a marker that
    will never come, and silently drops every heading in that tier.
    Recomputing per-tier keeps the decision self-consistent with whatever's
    actually being filtered.

    Falls back to whichever tier has the most candidates on its own if NO
    tier independently clears MIN_HEADING_CANDIDATES (very thin/short
    books) -- picking a single clean tier is still better than blending
    multiple different structural levels together, even below the usual
    floor."""
    best_idx, best_candidates = 0, []
    for i, tier_value in enumerate(tiers):
        texts = [(el.get("content") or "").strip() for el in all_headings if tier_of(el) == tier_value]
        has_chapter_markers = _has_reliable_chapter_markers(texts)
        candidates = _filter_and_normalize(texts, has_chapter_markers)
        if len(candidates) >= MIN_HEADING_CANDIDATES:
            return i, candidates
        if len(candidates) > len(best_candidates):
            best_idx, best_candidates = i, candidates
    return best_idx, best_candidates


# A tier with fewer candidates than this, considered on its own, is too
# thin to trust as a genuine "subtopics" level -- see _select_subtopic_tier.
# Lower than MIN_HEADING_CANDIDATES since subtopics are supplementary (a
# chapter legitimately having just 2 sections is normal), but a single
# stray heading (e.g. a garbled marketing blurb that happened to survive
# cover-title dedup because its exact text only appeared once, and whose
# font size happens to fall between the real topic and subtopic tiers) is
# noise, not a subtopics level.
SUBTOPIC_TIER_MIN_CANDIDATES = 2


def _select_subtopic_tier(all_headings: list[dict], tiers: list, tier_of, topic_tier_index: int) -> set:
    """Pick which tier (if any) becomes "subtopics" for whatever tier
    _select_topic_tier chose as "topics". NOT simply "whatever tier is
    immediately next in the sorted list" -- a stray thin tier (a single
    leftover junk heading whose font size happens to fall between the real
    topic and subtopic tiers) would otherwise get picked up instead of the
    real subtopic tier sitting just past it. Walk down from just after the
    topic tier and return the first tier whose own candidate count clears
    SUBTOPIC_TIER_MIN_CANDIDATES; if none do, there are no subtopics."""
    for i in range(topic_tier_index + 1, len(tiers)):
        texts = [(el.get("content") or "").strip() for el in all_headings if tier_of(el) == tiers[i]]
        has_chapter_markers = _has_reliable_chapter_markers(texts)
        candidates = _filter_and_normalize(texts, has_chapter_markers)
        if len(candidates) >= SUBTOPIC_TIER_MIN_CANDIDATES:
            return {tiers[i]}
    return set()


# Above this many flat, single-tier candidates, a font size that never
# varies across an entire book's headings is treated as a discrimination
# FAILURE rather than "this book's chapters just happen to render at one
# size" -- see extract_topics_from_headings point 3. A short book with,
# say, 8 same-size chapter headings is normal; 40+ same-size headings in a
# row is the flat-hierarchy failure mode.
FONT_TIER_FLAT_SUSPICIOUS_COUNT = 40


def _heading_level_tiers(headings: list[dict]) -> list[int]:
    """Distinct OpenDataLoader 'heading level' values used across a book's
    headings, smallest (most chapter-like) first. This is normally treated
    as the LESS trustworthy hierarchy signal (see _font_size_tiers' own
    docstring) -- but some professionally-typeset books lean on bold, color,
    or spacing rather than an actual size jump to show hierarchy, so their
    font sizes are uniform even though the publisher's own struct-tree
    heading-level tagging still distinguishes chapter-level headings from
    item-level ones. Used only as a fallback when font size can't
    discriminate at all (see extract_topics_from_headings)."""
    levels = {el.get("heading level") for el in headings}
    levels.discard(None)
    return sorted(levels)


def _round_font_size(size) -> float | None:
    """Round to the nearest 0.5pt so trivially different float sizes (e.g.
    11.98 vs 12.0, both nominally '12pt') land in the same tier."""
    if size is None:
        return None
    return round(float(size) * 2) / 2


def _font_size_tiers(headings: list[dict]) -> list[float]:
    """Distinct font sizes used across a book's heading elements, largest
    first -- the book's REAL visual hierarchy, independent of whatever
    (sometimes unreliable) 'heading level' number OpenDataLoader assigned."""
    sizes = {_round_font_size(el.get("font size")) for el in headings}
    sizes.discard(None)
    return sorted(sizes, reverse=True)


def _filter_and_normalize(texts_in_order: list[str], has_chapter_markers: bool) -> list[str]:
    """Shared tail end of candidate extraction: front-matter skip, generic/
    case-study/exercise filtering, chapter-label stripping, and dedup --
    used by every heading-candidate source (font-tier, heading-level
    fallback, and the synthetic paragraph-based detector) so they all get
    the exact same cleanup regardless of where the raw text came from.

    IMPORTANT: the front-matter marker check runs BEFORE the generic-
    heading filter, not after. A book's first real chapter is very
    commonly titled something generic like "1. Introduction" -- if the
    generic filter ran first, that heading would get skipped as generic
    BEFORE it ever got the chance to flip body_started, and every heading
    after it would then be wrongly treated as still-front-matter forever
    (since no later heading would match CHAPTER_START_RE either), silently
    producing zero topics for the whole book."""
    candidates: list[str] = []
    seen: set[str] = set()
    body_started = not has_chapter_markers
    for text in texts_in_order:
        if not text:
            continue
        if not body_started:
            if CHAPTER_START_RE.match(text):
                body_started = True
            else:
                continue  # still in front matter -- skip
        if _is_generic_heading(text):
            continue
        name = _normalize_topic_name(text)
        if not name:
            continue
        key = " ".join(name.lower().split())
        if key in seen:
            continue
        seen.add(key)
        candidates.append(name)
    return candidates


# A paragraph this much larger than the book's body-text size, short, and
# without sentence-ending punctuation is very likely a title that
# OpenDataLoader simply failed to tag as type=='heading' at all -- distinct
# from _looks_like_title_fragment in ingest.py (which only handles the
# split chapter-number case); this is a general last-resort detector for
# books with NO tagged headings whatsoever.
_SYNTHETIC_HEADING_SIZE_RATIO = 1.15
_SYNTHETIC_HEADING_MAX_CHARS = 80


def _synthetic_heading_candidates(kids: list[dict]) -> list[str]:
    """No element in this doc was tagged type=='heading' at all -- some
    poorly-tagged PDFs never get real heading elements, even though their
    titles still render at a visibly larger font than body text. Look for
    short, oversized, unpunctuated paragraph/caption elements as a manual
    heading proxy, using the same 'font size' field OpenDataLoader gives
    every element. Deliberately conservative: if there isn't enough signal
    to do this safely (too few paragraphs, no font-size data at all), it
    returns [] rather than guessing -- that's the genuine "scanned /
    no-text-layer PDF" case, which needs OCR (OpenDataLoader's hybrid mode),
    not a smarter local heuristic.
    """
    paragraphs = [
        el for el in kids
        if el.get("type") in ("paragraph", "caption") and (el.get("content") or "").strip()
    ]
    sizes = [el.get("font size") for el in paragraphs if el.get("font size") is not None]
    if len(paragraphs) < 10 or not sizes:
        return []

    sizes_sorted = sorted(sizes)
    body_size = sizes_sorted[len(sizes_sorted) // 2]  # median = the book's body-text size
    if not body_size:
        return []

    candidate_els = [
        el for el in paragraphs
        if (el.get("font size") or 0) >= body_size * _SYNTHETIC_HEADING_SIZE_RATIO
        and len(el.get("content", "")) <= _SYNTHETIC_HEADING_MAX_CHARS
        and not any(p in el.get("content", "") for p in ".!?;")
    ]
    if not candidate_els:
        return []

    texts = [(el.get("content") or "").strip() for el in candidate_els]
    has_chapter_markers = _has_reliable_chapter_markers(texts)
    return _filter_and_normalize(texts, has_chapter_markers)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _embedding_dedupe(candidates: list[str], threshold: float = TOPIC_DEDUPE_SIMILARITY_THRESHOLD) -> list[str]:
    """Collapse near-duplicate topic names using embedding similarity instead
    of an LLM call.

    Previously this walked candidates in document order and greedily folded
    each one into the FIRST existing cluster representative it was similar
    enough to -- which has two problems: (1) it only ever compares a new
    candidate against representatives, never against other already-merged
    members, so it can miss legitimate merges depending on what order
    candidates happen to arrive in; and (2) whichever variant appeared
    first in the book became the survivor regardless of whether it was the
    best-worded one (e.g. a truncated running-header fragment could win over
    the actual, well-formed chapter title just because OpenDataLoader
    emitted it first).

    DBSCAN with a cosine-distance metric and min_samples=1 fixes both: with
    min_samples=1 every point is its own core point, so DBSCAN reduces to
    clustering by connected components of the "similarity >= threshold"
    graph (pairwise, not representative-only) -- transitively-linked
    near-dupes end up in one cluster no matter what order they arrived in.
    Each cluster's REPRESENTATIVE is then chosen as the medoid (the member
    with the highest average similarity to the rest of its own cluster),
    not simply the first one seen, so an awkwardly-worded or truncated
    variant no longer wins purely on document position.

    Still just ONE batched /api/embed call for all candidates -- the
    clustering itself is local and cheap even for a few hundred short
    strings."""
    if not candidates:
        return []
    try:
        vectors = embed_texts(EMBED_MODEL, candidates)
    except OllamaError as e:
        log.warning(f"embedding dedupe failed ({e}), skipping to raw candidate list")
        return candidates

    X = np.asarray(vectors, dtype=float)
    # eps is a DISTANCE, so a similarity threshold becomes 1 - threshold.
    # min_samples=1: no candidate is ever treated as unclustered "noise" --
    # every topic must end up representing something, never get dropped.
    labels = DBSCAN(eps=1 - threshold, min_samples=1, metric="cosine").fit_predict(X)

    clusters: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(idx)

    representatives: list[tuple[int, str]] = []  # (first member's doc position, name)
    for members in clusters.values():
        if len(members) == 1:
            best_idx = members[0]
        else:
            best_idx, best_avg_sim = members[0], -1.0
            for i in members:
                sims = [_cosine(X[i], X[j]) for j in members if j != i]
                avg_sim = sum(sims) / len(sims)
                if avg_sim > best_avg_sim:
                    best_avg_sim, best_idx = avg_sim, i
        # Keep the cluster's position anchored to its EARLIEST member so
        # the overall list stays in document order even though the
        # representative name chosen might be a later-appearing variant.
        representatives.append((min(members), candidates[best_idx]))

    representatives.sort(key=lambda pair: pair[0])
    return [name for _, name in representatives]


def _merge_candidates(subject: str, candidates: list[str]) -> list[str]:
    if not candidates:
        return []
    # Cheap pre-dedupe (case/whitespace-insensitive) before anything else,
    # to keep later steps a reasonable size.
    seen = {}
    for c in candidates:
        key = " ".join(c.lower().split())
        if key not in seen:
            seen[key] = c
    unique_candidates = list(seen.values())[:MAX_CANDIDATE_TOPICS_FOR_MERGE]

    # Embedding-based near-duplicate clustering first -- catches most
    # cross-book near-dupes ("Big-O Notation" vs "Time Complexity (Big O)")
    # in milliseconds via one batched embedding call, no LLM needed for the
    # bulk of it.
    clustered = list(dict.fromkeys(_embedding_dedupe(unique_candidates)))

    if len(clustered) <= SKIP_LLM_CLEANUP_BELOW:
        return clustered

    # A small, fast validation pass over what's left: merges near-dupes the
    # embedding threshold missed (different enough vocabulary that cosine
    # similarity didn't catch it, e.g. "Functions as Objects" vs "Functions
    # as First-Class Objects"), and drops any non-concept that slipped past
    # the deterministic filters. This is NOT a reasoning/thinking model --
    # judging "are these the same concept" on a list of short phrases needs
    # no chain-of-thought, so a small non-reasoning model keeps this fast.
    try:
        raw = call_model(
            model=QWEN_MODEL,
            messages=[
                {"role": "system", "content": _VALIDATE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Subject: {subject}\n\nCandidate topics:\n" + json.dumps(clustered)},
            ],
            temperature=0.1,
            keep_alive=0,
            num_ctx=TOPIC_EXTRACTION_NUM_CTX,
            timeout=300,
        )
    except OllamaError as e:
        log.warning(f"topic validation pass failed for subject {subject} ({e}), keeping embedding-deduped list")
        return clustered

    validated = _parse_json_array(raw)
    if not validated:
        return clustered

    if len(validated) < len(clustered) * (1 - MAX_VALIDATION_SHRINK_RATIO):
        log.warning(
            f"topic validation pass for subject {subject} shrank {len(clustered)} -> {len(validated)} "
            f"candidates (more than {MAX_VALIDATION_SHRINK_RATIO:.0%}) -- looks like over-consolidation "
            f"rather than cleanup, discarding it and keeping the embedding-deduped list instead"
        )
        return clustered

    # The model is told to preserve order, but models don't always follow
    # ordering instructions exactly -- `clustered` is already in document-
    # structure order (book order, then chapter order within each book), so
    # re-sort the model's output to match it rather than trusting whatever
    # order it happened to return. This is what keeps topic ORDER fully
    # deterministic even though topic VALIDATION now uses an LLM.
    return _reorder_to_match(validated, clustered)


def _reorder_to_match(merged: list[str], reference: list[str]) -> list[str]:
    """Re-sort `merged` (the LLM validation pass's output) to match the
    relative order of `reference` (document-structure order) as closely as
    possible, instead of trusting the model's own output order. Each merged
    name is placed at the position of its BEST-matching reference candidate
    -- handles the common case of the model lightly rewording a name (e.g.
    "Big O Notation" -> "Big-O Notation") without losing its original slot.

    "Best" is decided by string similarity (difflib), not by which
    reference candidate happens to be scanned first: a naive "first
    containment match wins" approach can anchor e.g. "List Comprehensions
    and Lists" to the short, merely-coincidentally-contained entry "Lists"
    just because "Lists" was earlier in the reference list, when
    "List Comprehensions" is obviously the closer match. Scoring every
    containment candidate and keeping the highest-similarity one fixes
    that. Anything unmatched falls back to the end, in the order the model
    produced it in."""
    def norm(s: str) -> str:
        return " ".join(s.lower().split())

    ref_norms = [norm(r) for r in reference]
    ref_index_by_norm = {r: i for i, r in enumerate(ref_norms)}  # exact-match fast path

    def position_for(name: str) -> float:
        key = norm(name)
        if key in ref_index_by_norm:
            return ref_index_by_norm[key]
        best_i, best_score = None, -1.0
        for i, ref_key in enumerate(ref_norms):
            if ref_key in key or key in ref_key:
                score = difflib.SequenceMatcher(None, key, ref_key).ratio()
                if score > best_score:
                    best_score, best_i = score, i
        return best_i if best_i is not None else len(reference)  # unmatched -- push to the end

    return [name for _, name in sorted(
        enumerate(merged), key=lambda pair: (position_for(pair[1]), pair[0])
    )]


def _attach_subtopics(final_names: list[str], per_book_hierarchy: dict[str, list[dict]]) -> dict[str, list[str]]:
    """Given the final, deduped/cleaned topic names (the output of
    _merge_candidates) and each book's raw {"name", "subtopics"} hierarchy,
    reconstruct which subtopics belong to which final topic.

    Reuses the same best-match string-similarity logic as
    _reorder_to_match (difflib on containment matches) rather than
    threading cluster membership through the whole DBSCAN + LLM validation
    pipeline -- simpler, and just as accurate in practice, since a merged
    topic's final name is always either identical to, or a light rewording
    of, one of its raw source names. A raw topic that got dropped entirely
    during validation (e.g. the LLM correctly decided it wasn't a real
    concept) takes its subtopics down with it -- there's no final bucket
    left to attach them to, which is the right outcome."""
    def norm(s: str) -> str:
        return " ".join(s.lower().split())

    raw_entries: list[tuple[str, list[str]]] = []
    for book_hierarchy in per_book_hierarchy.values():
        for entry in book_hierarchy:
            raw_entries.append((entry.get("name", ""), entry.get("subtopics") or []))

    final_norms = [norm(n) for n in final_names]
    subtopics_by_final: dict[str, list[str]] = {n: [] for n in final_names}
    seen_by_final: dict[str, set[str]] = {n: set() for n in final_names}

    for raw_name, subs in raw_entries:
        if not raw_name or not subs:
            continue
        raw_key = norm(raw_name)
        if raw_key in final_norms:
            target = final_names[final_norms.index(raw_key)]
        else:
            best_i, best_score = None, -1.0
            for i, fkey in enumerate(final_norms):
                if fkey in raw_key or raw_key in fkey:
                    score = difflib.SequenceMatcher(None, raw_key, fkey).ratio()
                    if score > best_score:
                        best_score, best_i = score, i
            if best_i is None:
                continue
            target = final_names[best_i]
        for sub in subs:
            skey = norm(sub)
            if skey in seen_by_final[target]:
                continue
            seen_by_final[target].add(skey)
            subtopics_by_final[target].append(sub)

    return subtopics_by_final


def merge_subject_topics(subject: str, per_book_topics: dict[str, list[dict]]) -> list[dict]:
    """Combine every book's candidate topics (each with its own subtopics,
    see extract_topic_hierarchy_from_headings) for a subject into one clean
    master checklist, then merge with the existing checklist -- new topics
    are added (in document-structure order: book order, then chapter order
    within each book), existing topics (and their done/undone state, their
    position, AND any previously-attached subtopics) are preserved, and
    nothing already ticked off gets reset. Newly-discovered subtopics for
    an already-existing topic are unioned in rather than replacing what was
    there before.

    `per_book_topics` maps book key -> list of {"name", "subtopics"} dicts,
    i.e. the return shape of extract_topic_hierarchy_from_headings."""
    all_candidates: list[str] = []
    for hierarchy in per_book_topics.values():
        all_candidates.extend(entry.get("name", "") for entry in hierarchy if entry.get("name"))

    if not all_candidates:
        data = _load(subject)
        return [
            {"name": name, "subtopics": info.get("subtopics", [])}
            for name, info in data.get("topics", {}).items()
        ]

    clean_master_list = _merge_candidates(subject, all_candidates)
    subtopics_by_final = _attach_subtopics(clean_master_list, per_book_topics)

    data = _load(subject)
    existing = data.setdefault("topics", {})
    for name in clean_master_list:
        if name not in existing:
            existing[name] = {"done": False, "subtopics": subtopics_by_final.get(name, [])}
        else:
            existing_subs = existing[name].setdefault("subtopics", [])
            existing_sub_keys = {" ".join(s.lower().split()) for s in existing_subs}
            for sub in subtopics_by_final.get(name, []):
                key = " ".join(sub.lower().split())
                if key not in existing_sub_keys:
                    existing_sub_keys.add(key)
                    existing_subs.append(sub)

    _save(subject, data)
    return [
        {"name": name, "subtopics": info.get("subtopics", [])}
        for name, info in existing.items()
    ]


def get_checklist(subject: str) -> list[dict]:
    data = _load(subject)
    topics = data.get("topics", {})
    return [
        {
            "name": name,
            "done": bool(info.get("done", False)),
            "subtopics": info.get("subtopics", []),
        }
        for name, info in topics.items()
    ]


def set_topic_done(subject: str, topic_name: str, done: bool) -> list[dict]:
    data = _load(subject)
    topics = data.setdefault("topics", {})
    if topic_name not in topics:
        raise KeyError(f"Unknown topic '{topic_name}' for subject '{subject}'")
    topics[topic_name]["done"] = bool(done)
    _save(subject, data)
    return get_checklist(subject)


def progress_summary(subject: str) -> dict:
    data = _load(subject)
    topics = data.get("topics", {})
    done = sum(1 for info in topics.values() if info.get("done", False))
    total = len(topics)
    return {"total": total, "done": done, "remaining": total - done}


