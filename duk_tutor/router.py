"""
Stateful 4-Mode Turn Intent Router — stops redundant & off-topic retrieval on follow-ups.

Decides *before* running ChromaDB / BM25 / Cross-Encoder which path a turn needs:

    1. smalltalk      "hi", "thanks", "who are you?"
                      → Skip retrieval completely (0 ms).

    2. reused_pinned  Thread already pinned a course (e.g. Big Data Technologies) and user asks:
                      - Ordinal/structure follow-up: "can you tech me the first module first topic in depth"
                      - Pronoun/attribute follow-up: "explain module 2", "give me 5 MCQs", "credits?"
                      - Topic-grounded follow-up:    "explain Apache Spark RDDs with code" (terms exist inside pinned section!)
                      → Hydrate active_section_ids directly from memory (0 ms retrieval!).

    3. delta          Thread already pinned a course and user asks:
                      - "compare it with Data Security"  (keep pinned + fetch ONLY new course)
                      - "what other courses cover ML?"   (exclude already-seen section_ids!)
                      → Retrieve ONLY missing documents, never repeat the same ones.

    4. fresh          New course / new topic / explicit course switch ("syllabus of Data Security",
                      "what is taught in Reinforcement Learning?", "M4220252", "2024 syllabus").
                      → Run 2-tier cache → Hybrid Retrieval → update pinned context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .db import ConversationState
from .pdf_processing import tokenize
from .retriever import detect_year, extract_course_codes

# Explicit comparative / additive cues ("compare it with X", "other courses", "another one")
_COMPARE_CUES = re.compile(
    r"\b(compare(?:\s+(?:it|this|that))?\s+(?:with|to|and|vs\.?)|versus|\bvs\.?\b|"
    r"difference\s+between|similar\s+to|contrast\s+with|alongside|as\s+well\s+as)\b",
    re.IGNORECASE,
)

_ANOTHER_CUES = re.compile(
    r"\b(other\s+courses?|another\s+(?:course|subject|one|option|syllabus)|"
    r"what\s+else|any\s+other|different\s+course|more\s+courses?|besides\s+(?:this|that|it))\b",
    re.IGNORECASE,
)

# Explicit named-course request: "syllabus of Data Security", "modules of Machine Learning"
_NAMED_COURSE_REQ = re.compile(
    r"\b(?:syllabus|modules?|credits?|outcomes?|overview)\s+(?:of|for)\s+([a-z0-9][a-z0-9\s&\-]{2,})",
    re.IGNORECASE,
)

_PRONOUN_REF = re.compile(
    r"^(?:it|this|that|this\s+course|that\s+course|the\s+course|the\s+syllabus|same)\b",
    re.IGNORECASE,
)

# Follow-up / study-command / ordinal / syllabus-structure cues (including common typos!)
_PINNED_REUSE_CUES = re.compile(
    r"\b(it|its|it's|this|that|these|those|they|them|their|above|previous|earlier|same|"
    r"the\s+course|this\s+course|that\s+course|the\s+syllabus|this\s+syllabus|"
    r"(?:first|second|third|fourth|fifth|sixth|last|next|1st|2nd|3rd|4th|5th)\s+"
    r"(?:module|modul|unit|topic|topc|part|chapter|section|outcome|co|one)|"
    r"(?:module|modul|unit|topic|topc|part|chapter|co|po)\s*\d+|"
    r"each\s+(?:module|unit|topic)|all\s+(?:the\s+)?(?:modules|units|topics)|every\s+(?:module|unit|topic)|"
    r"reference(?:\s+books?)?|textbooks?|prerequisites?|course\s+outcomes?|credits?\s+(?:of|for)\s+(?:it|this|that)|"
    r"which\s+(?:course|program(?:me)?)|what\s+about|"
    r"in\s+depth|deep\s+dive|in\s+detail|more\s+detail|step\s+by\s+step|"
    r"(?:explain|explan|explian)\s+(?:more|further|again|simply|better|in\s+detail|in\s+depth|this|that|it|the)|"
    r"elaborate|simplify|summarize|summarise|in\s+short|tl;?dr|break\s+(?:it\s+)?down|"
    r"give\s+(?:me\s+)?(?:an?\s+)?(?:example|examples|analogy|code|quiz|mcqs?|questions?|notes|study\s+plan)|"
    r"quiz\s+me|test\s+me|practice\s+questions?|"
    r"(?:teach|tech|teah)\s+me|"
    r"continue|go\s+on|keep\s+going)\b",
    re.IGNORECASE,
)

# Extract the new target after "compare it with <target>" / "vs <target>"
_COMPARE_TARGET = re.compile(
    r"(?:compare(?:\s+(?:it|this|that))?\s+(?:with|to|and)|versus|\bvs\.?\b|contrast\s+with|similar\s+to)\s+(.+)",
    re.IGNORECASE,
)

# Generic conversational/study/structure words (NOT course/subject identifiers!)
_GENERIC_STUDY_WORDS = {
    "can", "could", "would", "please", "pls", "plz", "want", "need", "help", "tell", "show",
    "give", "get", "know", "learn", "study", "understand", "cover", "covered", "covering",
    "teach", "tech", "teah", "explain", "explan", "explian", "elaborate", "describe", "discuss",
    "simplify", "summarize", "summarise", "detail", "details", "detailed", "depth", "deep",
    "dive", "step", "simple", "simply", "better", "clearly", "more", "further", "again", "full",
    "whole", "entire", "complete", "brief", "short", "overview", "summary", "notes", "example",
    "examples", "analogy", "code", "quiz", "mcq", "mcqs", "question", "questions", "practice",
    "test", "exam", "important", "key", "main", "list", "all", "every", "each", "both",
    "first", "second", "third", "fourth", "fifth", "sixth", "last", "next", "previous", "above",
    "1st", "2nd", "3rd", "4th", "5th", "one", "two", "three", "four", "five",
    "module", "modules", "modul", "unit", "units", "topic", "topics", "topc", "part", "parts",
    "chapter", "chapters", "section", "sections", "syllabus", "syllbus", "content", "cotnent",
    "course", "courses", "subject", "program", "programme", "credits", "credit", "level",
    "outcome", "outcomes", "reference", "references", "book", "books", "textbook", "textbooks",
    "prerequisite", "prerequisites", "continue", "keep", "going", "same", "also", "too",
    "1", "2", "3", "4", "5", "6", "co1", "co2", "co3", "co4", "co5", "po1", "po2", "po3",
}


def _subject_tokens(query: str) -> set[str]:
    """Return meaningful domain/subject tokens, stripping generic study & structure words."""
    return {t for t in tokenize(query) if t not in _GENERIC_STUDY_WORDS and len(t) >= 2}


def _names_different_course(query: str, active_course: str) -> bool:
    """True when the student explicitly asks 'syllabus/modules/credits of <Other Course>'."""
    m = _NAMED_COURSE_REQ.search(query)
    if not m:
        return False
    target = m.group(1).strip(" ?.!")
    if _PRONOUN_REF.match(target):
        return False
    target_toks = _subject_tokens(target)
    if not target_toks:
        return False
    active_toks = _subject_tokens(active_course)
    # If the named target shares < 75% of its tokens with active_course, it's a different course!
    overlap = len(target_toks & active_toks) / len(target_toks)
    return overlap < 0.75


# Deep study / reasoning cues that warrant the large Teacher foundation model
_TEACHER_DEEP_CUES = re.compile(
    r"\b(teach|tech\s+me|explain|elaborate|in\s+depth|deep\s+dive|step\s+by\s+step|"
    r"compare|versus|\bvs\.?\b|difference|analogy|example|code|implement|python|"
    r"quiz|mcqs?|practice\s+questions?|study\s+plan|why\s+does|how\s+does|derive|proof|"
    r"architecture|summarize|summarise)\b",
    re.IGNORECASE,
)

# Short, deterministic single-attribute syllabus lookups that a small Student model handles easily
_SIMPLE_LOOKUP_CUES = re.compile(
    r"\b(how\s+many\s+credits?|credits?\s+(?:of|for|is)|course\s+code|what\s+level|level\s+(?:of|is)|"
    r"credit\s+split|which\s+school)\b",
    re.IGNORECASE,
)


def classify_model_tier(
    query: str,
    *,
    retrieval_mode: str = "fresh",
    confident: bool = True,
) -> tuple[str, str]:
    """
    Cognitive controller tier classifier: decides whether a turn belongs on the
    small local quantized Student LLM or the large remote Teacher LLM.

    Returns (tier, reason) where tier ∈ {"student", "teacher"}.
    """
    q = query.strip()
    if retrieval_mode == "smalltalk":
        return "student", "smalltalk"
    if retrieval_mode == "delta":
        return "teacher", "multi_course_synthesis"
    if not confident:
        return "teacher", "low_confidence_fallback"
    if _TEACHER_DEEP_CUES.search(q):
        return "teacher", "deep_teaching_or_reasoning"
    if _SIMPLE_LOOKUP_CUES.search(q) and len(q.split()) <= 12:
        return "student", "simple_factual_lookup"
    if len(q.split()) <= 5 and retrieval_mode == "reused_pinned":
        return "student", "short_pinned_lookup"
    return "teacher", "general_academic"


@dataclass
class TurnDecision:
    mode: str                                            # smalltalk | reused_pinned | delta | fresh
    search_query: str
    reuse_section_ids: list[str] = field(default_factory=list)
    exclude_section_ids: set[str] = field(default_factory=set)
    course_codes: list[str] = field(default_factory=list)
    year_filter: str | None = None
    keep_pinned_on_delta: bool = False
    reason: str = ""


def route_turn(
    query: str,
    state: ConversationState | None,
    *,
    is_smalltalk_fn,
    explicit_year: str | None = None,
    default_year: str | None = None,
    active_texts: list[str] | None = None,
) -> TurnDecision:
    """
    Deterministic, zero-latency (< 0.5 ms) router combining:
      1. Structural/ordinal/typo-tolerant follow-up detection
      2. Explicit named-course switch detection ("syllabus of Data Security")
      3. Lexical grounding against already-pinned section texts ("explain Spark RDDs")
    """
    q = query.strip()
    if is_smalltalk_fn(q):
        return TurnDecision(mode="smalltalk", search_query=q, reason="greeting_or_smalltalk")

    codes = extract_course_codes(q)
    named_year = detect_year(q)
    effective_year = explicit_year or named_year or default_year

    has_pinned = bool(state and state.active_section_ids)
    active_ids = list(state.active_section_ids) if state else []
    seen_ids = set(state.seen_section_ids) if state else set()
    active_course = (state.active_course if state else "") or ""

    if not has_pinned:
        return TurnDecision(
            mode="fresh",
            search_query=q,
            course_codes=codes,
            year_filter=effective_year,
            reason="no_pinned_context",
        )

    # Case 1: Explicit comparison ("compare it with Data Security") -> keep pinned + fetch ONLY new course
    if _COMPARE_CUES.search(q):
        m = _COMPARE_TARGET.search(q)
        target_q = m.group(1).strip(" ?.!") if m else q
        return TurnDecision(
            mode="delta",
            search_query=target_q or q,
            reuse_section_ids=active_ids[:1],
            exclude_section_ids=set(active_ids),
            course_codes=codes,
            year_filter=effective_year,
            keep_pinned_on_delta=True,
            reason="comparative_delta_retrieval",
        )

    # Case 2: Exploratory "show me another / other courses" -> exclude ALL previously seen sections!
    if _ANOTHER_CUES.search(q):
        delta_q = f"{active_course} {q}".strip() if active_course and len(q.split()) <= 5 else q
        return TurnDecision(
            mode="delta",
            search_query=delta_q,
            reuse_section_ids=[],
            exclude_section_ids=seen_ids,
            course_codes=codes,
            year_filter=effective_year,
            keep_pinned_on_delta=False,
            reason="novelty_exclude_seen_sections",
        )

    # Case 3: Explicit course code, year switch, or "syllabus of <Different Course>" -> fresh search
    if codes:
        return TurnDecision(
            mode="fresh",
            search_query=q,
            course_codes=codes,
            year_filter=effective_year,
            reason="explicit_course_code",
        )
    if named_year:
        return TurnDecision(
            mode="fresh",
            search_query=q,
            course_codes=codes,
            year_filter=effective_year,
            reason="explicit_year_switch",
        )
    if _names_different_course(q, active_course):
        return TurnDecision(
            mode="fresh",
            search_query=q,
            course_codes=codes,
            year_filter=effective_year,
            reason="named_different_course",
        )

    # Build vocabulary of the currently pinned syllabus section(s) for grounded follow-up checks
    subj_toks = _subject_tokens(q)
    pinned_vocab: set[str] = set()
    if active_texts:
        for txt in active_texts:
            pinned_vocab.update(tokenize(txt))
    elif active_course:
        pinned_vocab.update(tokenize(active_course))

    # Case 4a: Pure follow-up / study instruction with NO new subject words
    # e.g. "can you tech me the first module first topic in depth", "give me 5 MCQs", "credits?"
    if not subj_toks:
        return TurnDecision(
            mode="reused_pinned",
            search_query=f"{active_course} — {q}" if active_course else q,
            reuse_section_ids=active_ids,
            year_filter=effective_year,
            reason="pure_followup_no_new_subject",
        )

    # Case 4b: Subject words in the query are ALREADY covered inside the pinned syllabus section!
    # e.g. "explain Apache Spark RDDs in depth" while Big Data Technologies is pinned
    if pinned_vocab:
        in_pinned_ratio = len(subj_toks & pinned_vocab) / len(subj_toks)
        if in_pinned_ratio >= 0.75:
            return TurnDecision(
                mode="reused_pinned",
                search_query=f"{active_course} — {q}" if active_course else q,
                reuse_section_ids=active_ids,
                year_filter=effective_year,
                reason="topic_grounded_in_pinned_section",
            )

    # Case 4c: Explicit follow-up cue ("teach me module 2", "explain it") with no contradictory new course
    if _PINNED_REUSE_CUES.search(q) and (not pinned_vocab or len(subj_toks) <= 2):
        return TurnDecision(
            mode="reused_pinned",
            search_query=f"{active_course} — {q}" if active_course else q,
            reuse_section_ids=active_ids,
            year_filter=effective_year,
            reason="followup_on_pinned_context",
        )

    # Case 5: Standalone new topic (e.g. "What is taught in Reinforcement Learning?" or "Contributing to Stockfish")
    return TurnDecision(
        mode="fresh",
        search_query=q,
        course_codes=codes,
        year_filter=effective_year,
        reason="new_topic",
    )
