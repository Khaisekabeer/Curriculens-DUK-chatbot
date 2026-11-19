"""
PDF → clean text → course sections → chunks.

Pipeline for a single syllabus PDF:

    extract_text()        raw text, page by page (PyMuPDF)
    clean_text()          fix unicode, re-join broken lines, drop CO-PO tables
    split_into_sections() one section per course (uses the "Course Code" header)
    chunk_section()       sliding window inside a section, each chunk gets a
                          "contextual header" so it never loses its course name
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# Some DUK PDFs are slightly corrupted; don't spam the console about it.
pymupdf.TOOLS.mupdf_display_errors(False)


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class SourceDocument:
    """One unique syllabus text. Several PDFs can map to the same document."""

    text: str
    school: str
    programs: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)

    @property
    def doc_id(self) -> str:
        return content_hash(self.text)[:12]


@dataclass
class Section:
    """A contiguous part of a syllabus, usually exactly one course."""

    text: str
    course_code: str = ""
    course_title: str = ""
    credits: str = ""
    level: str = ""
    credit_split: str = ""


@dataclass
class Chunk:
    """The unit we embed, index and retrieve."""

    chunk_id: str
    text: str                      # header + body: what gets embedded / shown to the LLM
    metadata: dict


# ============================================================
# EXTRACTION
# ============================================================

_PAGE_NUMBER = re.compile(r"\s*\d{1,3}\s*")


def strip_page_number(page_text: str) -> str:
    """
    Drop a bare number on the first or last line of a page (the page number).

    Only the page edges are checked: a bare number *inside* a page is often
    real data (e.g. the credits column "3" of a course table).
    Removing page numbers also makes the same course page identical across
    programme PDFs (page 35 in one, page 38 in another) so dedup can merge them.
    """
    lines = page_text.strip().splitlines()   # blank lines inside are kept (paragraph breaks)
    if lines and _PAGE_NUMBER.fullmatch(lines[-1]):
        lines.pop()
    if lines and _PAGE_NUMBER.fullmatch(lines[0]):
        lines.pop(0)
    return "\n".join(lines)


def extract_text(pdf_path: Path) -> str:
    """Extract all text from a PDF. Returns "" for unreadable files."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            return "\n\n".join(strip_page_number(page.get_text("text")) for page in doc)
    except Exception:
        return ""


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ============================================================
# CLEANING
# ============================================================

_UNICODE_FIXES = {
    "–": "-", "—": "-", "‘": "'", "’": "'",
    "“": '"', "”": '"', " ": " ", "\x0c": "", "�": "'",
}

# The CO→PO mapping table extracts as a long vertical stream of digits
# ("PO1 PO2 ... CO1 1 1 3 3 ..."). It carries almost no meaning for a
# language model and wastes context, so we replace it with a marker.
_CO_PO_TABLE = re.compile(
    r"Mapping of course outcomes with programme outcomes.*?(?=\bModule\b|\bUnit\b|$)",
    re.IGNORECASE | re.DOTALL,
)


def clean_text(text: str) -> str:
    """Normalize PDF text into compact, readable prose."""

    for bad, good in _UNICODE_FIXES.items():
        text = text.replace(bad, good)

    # PDF text has a newline at the end of every *visual* line. Re-join lines
    # into paragraphs: blank line = paragraph break, otherwise = a space.
    paragraphs = []
    current: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))

    text = "\n".join(paragraphs)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = _CO_PO_TABLE.sub("[CO-PO mapping table omitted] ", text)
    return text.strip()


# ============================================================
# COURSE-AWARE SECTIONING
# ============================================================

# DUK schools format their course pages differently, so we keep one regex per
# layout. Each regex matches the *start* of a course and captures code+title.
_CODE = r"(?P<code>\b[A-Z]{1,5}\d{5,8}[A-Z]?\b)"
_COURSE_PATTERNS = [
    # School of Digital Sciences 2023-2026:
    #   Course Code Title of the course Credits Level Credit Split ...
    #   M4220252 Web Engineering 3 400 2-1-0-0
    # (some rows have no code, "Nil" credits, or a page number in between)
    re.compile(
        r"Course\s+Code\s+Title\s+of\s+the\s+course\s+Credits\s+Level\s+Credit\s+Split"
        r"\s+Lecture-Lab-\s*Seminar-\s*Project(?:\s+\d{1,3})?\s+"
        r"(?:" + _CODE + r"\s+)?(?P<title>[A-Za-z][^\n]{2,120}?)\s+(?:\d{1,2}|Nil)\s+\d{3}\b",
        re.IGNORECASE,
    ),
    # School of Digital Sciences 2022:
    #   Course Code Course Name L-T-P Credits Level
    #   M1220121 Introduction to Computer Science 3-1-0-3 100
    re.compile(
        r"Course\s+Code\s+Course\s+Name\s+L-T-P.{0,80}?"
        + _CODE + r"\s+(?P<title>[A-Za-z][^\n]{2,120}?)\s+\d-\d-\d-\d",
        re.DOTALL,
    ),
    # School of Electronic Systems and Automation:
    #   Course Title: Mixed Signal VLSI physical design lab Course Code: M4110040
    re.compile(
        r"Course\s+Title:\s*(?P<title>[^\n]{2,150}?)\s+Course\s+Code:\s*" + _CODE
    ),
    # School of Informatics (Ecology):
    #   M3321010 Population and Community and Ecosystem Ecology (2 credits)
    re.compile(
        r"^" + _CODE + r"\s+(?P<title>[A-Za-z][^\n]{2,150}?)\s*\(\d+\s+credits?\)",
        re.MULTILINE | re.IGNORECASE,
    ),
]

# Course-*list* tables match the headers too; a real course page talks
# about outcomes / modules / references.
_COURSE_BODY_MARKERS = (
    "course outcome", "learning outcome", "module", "unit", "references",
    "course aim", "co1",
)


def _line_start(text: str, pos: int) -> int:
    return text.rfind("\n", 0, pos) + 1


def _sections_for_pattern(text: str, pattern: re.Pattern) -> list[Section]:
    matches = list(pattern.finditer(text))
    if not matches:
        return [Section(text=text)]

    starts = [_line_start(text, m.start()) for m in matches]
    sections: list[Section] = []
    if starts[0] > 0:
        sections.append(Section(text=text[: starts[0]].strip()))

    bounds = starts + [len(text)]
    for m, begin, end in zip(matches, bounds, bounds[1:]):
        body = text[begin:end].strip()
        code, title = m.group("code") or "", m.group("title").strip(" -:")
        if not any(marker in body.lower() for marker in _COURSE_BODY_MARKERS):
            code, title = "", ""
        facts = parse_course_facts(body, title) if title else {}
        if title:
            body = mark_modules(body)
        sections.append(Section(text=body, course_code=code, course_title=title, **facts))

    return [s for s in sections if s.text]


_MODULE_TABLE = re.compile(r"\bModule\s+Content\b", re.IGNORECASE)
_MODULE_END = re.compile(r"\b(References|Text\s*Books?|Reference\s+Books?)\b", re.IGNORECASE)
_MODULE_NUMBER = re.compile(r"(?<![\w.\-/])(\d{1,2})\s+(?=[A-Z])")


def mark_modules(body: str) -> str:
    """
    "Module Content 1 Design, HTML5 ... 2 Introduction to Java Script ..."
      → "Module Content\nModule 1: Design, HTML5 ...\nModule 2: Introduction to Java Script ..."

    The module table extracts as one run-on line with bare numbers, and the
    LLM mis-numbered modules (it merged module 2 into module 1). We only turn
    a number into a marker if it is the NEXT expected module number (1, 2, 3…)
    and sits between "Module Content" and "References", so stray numbers
    like "3 Credits" are left alone.
    """
    start = _MODULE_TABLE.search(body)
    if not start:
        return body
    end_m = _MODULE_END.search(body, start.end())
    end = end_m.start() if end_m else len(body)

    table, out, pos, expected = body[start.end():end], [], 0, 1
    for m in _MODULE_NUMBER.finditer(table):
        if int(m.group(1)) != expected:
            continue
        out.append(table[pos:m.start()].rstrip())
        out.append(f"\nModule {expected}: ")
        pos, expected = m.end(), expected + 1
    if expected <= 2:          # found fewer than 2 modules: not a module table, leave it
        return body
    out.append(table[pos:])
    return body[: start.end()] + "".join(out) + ("\n" if end_m else "") + body[end:]


def parse_course_facts(body: str, title: str) -> dict:
    """
    Pull credits / level / credit split out of the course header row.

    The raw row reads "M4220252 Web Engineering 3 400 2-1-0-0" — bare numbers
    the LLM misread as "Credits: 400". Naming them in the chunk header
    ("Credits: 3 · Level: 400 · ...") removes the ambiguity.
    """
    head = body[:800]
    facts = {}
    # Digital Sciences: "<title> 3 400 2-1-0-0"   (credits may be "Nil")
    m = re.search(re.escape(title) + r"\s+(\d{1,2}|Nil)\s+(\d{3})(?:\s+(\d-\d-\d-\d))?", head, re.IGNORECASE)
    if m:
        split = f"{m.group(3)} (Lecture-Lab-Seminar-Project)" if m.group(3) else ""
        return {"credits": m.group(1), "level": m.group(2), "credit_split": split}
    # Digital Sciences 2022: "<title> 3-1-0-3 100" = L-T-P 3-1-0, 3 credits, level 100
    m = re.search(re.escape(title) + r"\s+(\d)-(\d)-(\d)-(\d{1,2})\s+(\d{3})", head, re.IGNORECASE)
    if m:
        return {"credits": m.group(4), "level": m.group(5),
                "credit_split": f"{m.group(1)}-{m.group(2)}-{m.group(3)} (Lecture-Tutorial-Practical)"}
    # Electronic Systems: "Credits: 3"
    if m := re.search(r"Credits:\s*(\d{1,2})", head):
        facts["credits"] = m.group(1)
    # Ecology: "(2 credits)"
    elif m := re.search(r"\((\d{1,2})\s+credits?\)", head, re.IGNORECASE):
        facts["credits"] = m.group(1)
    if m := re.search(r"\((\d{3})\)", head):          # "... design (400) - 3 (PE)"
        facts["level"] = m.group(1)
    return facts


def split_into_sections(text: str) -> list[Section]:
    """
    Split a cleaned syllabus into course sections.

    We try every known layout and keep the one that finds the most courses.
    Text before the first course (programme overview, POs, credit tables)
    becomes an untitled section.
    """
    best = [Section(text=text)]
    best_count = 0
    for pattern in _COURSE_PATTERNS:
        sections = _sections_for_pattern(text, pattern)
        count = sum(1 for s in sections if s.course_title)
        if count > best_count:
            best, best_count = sections, count
    return best


# ============================================================
# CHUNKING
# ============================================================

def sliding_window(text: str, size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping windows, preferring to break at a paragraph
    or sentence boundary in the second half of the window.
    """
    if len(text) <= size:
        return [text] if text.strip() else []

    windows = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n", ". ", "; ", ", "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            windows.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return windows


def build_header(doc: SourceDocument, section: Section) -> str:
    """
    Contextual chunk header. Prepending this to every chunk means that even
    "Module 4: Django CRUD ..." still says which course/programme it is from,
    for the embedder, for BM25 and for the LLM.
    """
    lines = [
        f"School: {doc.school}",
        f"Programmes: {'; '.join(doc.programs)}",
        f"Syllabus year(s): {', '.join(doc.years)}",
    ]
    if section.course_title:
        code = f" ({section.course_code})" if section.course_code else ""
        lines.append(f"Course: {section.course_title}{code}")
        facts = [
            f"Credits: {section.credits}" if section.credits else "",
            f"Level: {section.level}" if section.level else "",
            f"Credit split: {section.credit_split}" if section.credit_split else "",
        ]
        if any(facts):
            lines.append(" · ".join(f for f in facts if f))
    else:
        lines.append("Section: Programme overview / structure")
    return "\n".join(lines)


def section_key(section: Section) -> str:
    """
    Dedup key: whitespace-insensitive but NOT number-insensitive, so a course
    whose credits changed between years (3 → 4) stays a separate section.
    """
    return content_hash(re.sub(r"\s+", " ", section.text).strip())


def dedupe_sections(docs: list[SourceDocument]) -> list[tuple[Section, SourceDocument]]:
    """
    Each 2026 programme has its own PDF, but they share most course pages
    word-for-word. Merge identical sections and union their programmes/years,
    so "Web Engineering" is stored once, labelled with every programme using it.
    Returns (section, merged-metadata document) pairs.
    """
    merged: dict[str, tuple[Section, SourceDocument]] = {}
    for doc in docs:
        for section in split_into_sections(doc.text):
            key = section_key(section)
            if key not in merged:
                meta = SourceDocument(text="", school=doc.school, programs=list(doc.programs),
                                      years=list(doc.years), paths=list(doc.paths))
                merged[key] = (section, meta)
                continue
            meta = merged[key][1]
            meta.programs = sorted(set(meta.programs) | set(doc.programs))
            meta.years = sorted(set(meta.years) | set(doc.years))
            meta.paths += doc.paths
    return list(merged.values())


def chunk_section(section: Section, meta: SourceDocument, size: int, overlap: int) -> list[Chunk]:
    header = build_header(meta, section)
    key = section_key(section)[:12]
    windows = sliding_window(section.text, size, overlap)
    return [
        Chunk(
            chunk_id=f"{key}-c{w_idx:02d}",
            text=f"{header}\n\n{body}",
            metadata={
                "section_id": key,
                "part": w_idx + 1,             # used to re-assemble the full
                "n_parts": len(windows),       # section ("small-to-big")
                "school": meta.school,
                "programs": "; ".join(meta.programs),
                "years": ",".join(meta.years),
                "course_code": section.course_code,
                "course_title": section.course_title,
                "credits": section.credits,
                "source_pdf": meta.paths[0] if meta.paths else "",
                # Chroma metadata values must be scalars, so we store
                # one boolean flag per year to allow year filtering.
                **{f"year_{y}": True for y in meta.years},
            },
        )
        for w_idx, body in enumerate(windows)
    ]


def chunk_documents(docs: list[SourceDocument], size: int, overlap: int) -> list[Chunk]:
    """Dedupe sections across all documents, then chunk each unique section."""
    return [c for section, meta in dedupe_sections(docs) for c in chunk_section(section, meta, size, overlap)]


def chunk_document(doc: SourceDocument, size: int, overlap: int) -> list[Chunk]:
    """Chunk a single document (convenience wrapper, used in tests)."""
    return chunk_documents([doc], size, overlap)


# ============================================================
# PATH METADATA
# ============================================================

def parse_path_metadata(pdf_path: Path) -> dict:
    """data/pdfs/<school>/<program>/<year>.pdf → {school, program, year}."""
    parts = pdf_path.parts
    try:
        i = parts.index("pdfs")
    except ValueError:
        return {"school": "Unknown", "program": "Unknown", "year": pdf_path.stem}

    def pretty(s: str) -> str:
        s = s.replace("_", " ")
        s = re.sub(r"\s*[-–]\s*Digital University Kerala\s*$", "", s)
        return s.strip()

    return {
        "school": pretty(parts[i + 1]) if len(parts) > i + 1 else "Unknown",
        "program": pretty(parts[i + 2]) if len(parts) > i + 2 else "Unknown",
        "year": pdf_path.stem,
    }


# ============================================================
# BM25 TOKENIZER
# ============================================================

_TOKEN = re.compile(r"[a-z0-9]+(?:[.+#][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it of on or that the "
    "this to was were will with what which who how can i me my you your "
    "do does did about tell give show list".split()
)


def tokenize(text: str) -> list[str]:
    """
    Lowercase word tokenizer for BM25.

    The old version used text.split(" "), which kept punctuation and newlines
    attached ("engineering," != "engineering"). This keeps course codes
    (m4220252), versions (html5, css3) and things like "node.js" intact.
    """
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]
