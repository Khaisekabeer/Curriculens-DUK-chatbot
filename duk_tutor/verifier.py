"""
Zero-latency Online Answer Verifier for the Teacher → Verifier → Student Flywheel.

Runs asynchronously in a background thread *after* the reply finishes streaming
(0 ms impact on user latency) and scores every generated answer on 4 axes:

    1. Non-Refusal & Completeness (0.25)  Catches canned refusals, errors, and repetition loops
    2. Citation Validity          (0.25)  Checks [S#] references exist and aren't phantom IDs
    3. Grounded Fact Fidelity     (0.35)  Verifies course codes & domain tokens against SOURCES
    4. Pedagogy & Structure       (0.15)  Rewards clear Markdown structure (headings/bullets/code)

High-scoring Teacher (Gemini) turns (`score >= verify_min_score`, no critical flags,
not thumbs-downed) are automatically approved as gold RAFT / SFT training examples
for distilling into the local quantized Student LLM via `finetune/train_llm_qlora.py`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .pdf_processing import tokenize
from .retriever import extract_course_codes

_CANNED_REFUSAL = re.compile(
    r"(?:^|\b)(?:i\s+can'?t\s+help\s+with\s+this\s+request|"
    r"i\s+cannot\s+fulfill\s+this\s+request|"
    r"as\s+an\s+ai\s+language\s+model,?\s+i\s+(?:cannot|can'?t)|"
    r"i'?m\s+sorry,?\s+but\s+i\s+can'?t\s+assist\s+with\s+that)",
    re.IGNORECASE,
)

_CITE_TAG = re.compile(r"\[S(\d+)\]")
_STRUCTURE_MARK = re.compile(r"(?:^#{1,3}\s|^\s*[-*]\s|\*\*.+?\*\*|```)", re.MULTILINE)


@dataclass
class VerificationResult:
    score: float
    approved: bool
    breakdown: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)


def _has_repetition_loop(text: str) -> bool:
    """Detect degenerate small-model loops (same 6-word n-gram repeated >= 3 times)."""
    words = text.lower().split()
    if len(words) < 24:
        return False
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - 5):
        gram = tuple(words[i : i + 6])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= 3:
            return True
    return False


def verify_answer(
    *,
    query: str,
    answer: str,
    sources: list[dict],
    source_texts: list[str] | None = None,
    retrieval_mode: str = "",
    confident: bool | None = True,
    min_score: float = 0.78,
    user_feedback: int = 0,
) -> VerificationResult:
    """
    Deterministic, < 1 ms verifier suitable for running asynchronously after every turn.
    """
    ans = (answer or "").strip()
    flags: list[str] = []

    # Immediate disqualifiers
    if not ans or len(ans) < 12 or "⚠ Could not reach" in ans:
        return VerificationResult(
            score=0.0,
            approved=False,
            breakdown={"completeness": 0.0, "citations": 0.0, "grounding": 0.0, "structure": 0.0},
            flags=["empty_or_error"],
        )

    if _CANNED_REFUSAL.search(ans):
        return VerificationResult(
            score=0.0,
            approved=False,
            breakdown={"completeness": 0.0, "citations": 0.0, "grounding": 0.0, "structure": 0.0},
            flags=["canned_refusal"],
        )

    # 1. Completeness & non-repetition (0.25)
    comp_score = 0.25
    if _has_repetition_loop(ans):
        comp_score = 0.05
        flags.append("repetition_loop")
    elif len(ans) < 40 and retrieval_mode != "smalltalk":
        comp_score = 0.15
        flags.append("very_short")

    # 2. Citation validity (0.25)
    n_src = len(sources)
    cited_nums = [int(n) for n in _CITE_TAG.findall(ans)]
    phantom = [n for n in cited_nums if n < 1 or n > n_src]
    if retrieval_mode == "smalltalk" or n_src == 0:
        cite_score = 0.25 if not phantom else 0.05
    elif phantom:
        cite_score = 0.05
        flags.append("phantom_citation")
    elif cited_nums:
        cite_score = 0.25
    else:
        # Uncited answer when confident sources existed: mild penalty (still valid for pure teaching)
        cite_score = 0.15 if confident else 0.22
        if confident:
            flags.append("missing_citation")

    # 3. Grounded fact fidelity (0.35)
    corpus_text = "\n".join(source_texts or [s.get("preview", "") + " " + s.get("label", "") for s in sources])
    allowed_codes = set(extract_course_codes(corpus_text)) | set(extract_course_codes(query))
    answer_codes = set(extract_course_codes(ans))
    invented_codes = answer_codes - allowed_codes

    if invented_codes:
        ground_score = 0.0
        flags.append(f"ungrounded_course_code:{','.join(sorted(invented_codes))}")
    elif retrieval_mode == "smalltalk" or not corpus_text.strip():
        ground_score = 0.35
    else:
        src_vocab = set(tokenize(corpus_text))
        ans_toks = [t for t in tokenize(ans) if len(t) >= 4]
        if not ans_toks:
            ground_score = 0.25
        else:
            overlap = sum(1 for t in ans_toks if t in src_vocab) / len(ans_toks)
            # Teaching answers legitimately add analogies/examples, so >= 25% overlap is well-grounded
            ground_score = round(min(0.35, 0.15 + 0.20 * min(1.0, overlap / 0.30)), 3)

    # 4. Structure & pedagogical clarity (0.15)
    marks = len(_STRUCTURE_MARK.findall(ans))
    if retrieval_mode == "smalltalk":
        struct_score = 0.15
    elif marks >= 2:
        struct_score = 0.15
    elif marks == 1:
        struct_score = 0.11
    else:
        struct_score = 0.07

    total = round(comp_score + cite_score + ground_score + struct_score, 3)

    # Human-in-the-loop feedback adjustment
    hard_fail = bool(invented_codes) or "repetition_loop" in flags or "phantom_citation" in flags
    if user_feedback == -1:
        flags.append("user_thumbs_down")
        approved = False
    elif user_feedback == 1 and not hard_fail:
        total = round(min(1.0, total + 0.15), 3)
        approved = True
    else:
        approved = (total >= min_score) and (not hard_fail) and (retrieval_mode != "smalltalk")

    return VerificationResult(
        score=total,
        approved=approved,
        breakdown={
            "completeness": round(comp_score, 3),
            "citations": round(cite_score, 3),
            "grounding": round(ground_score, 3),
            "structure": round(struct_score, 3),
        },
        flags=flags,
    )
