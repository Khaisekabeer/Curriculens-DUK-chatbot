"""
The Tutor: orchestrates one RAG turn.

    1. condense    follow-up → standalone question   ("which course is it for?"
                   → "Which programme is Web Engineering (M4220252) part of?")
    2. retrieve    hybrid search (+ year filter if the student names a year)
    3. augment     build a prompt: rules + numbered sources + history + question
    4. generate    stream the answer from the LLM

The CLI, the web API and the eval harness all call this one class, so they
always behave identically.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime

from .config import Settings, get_settings
from .llm import LLM
from .pdf_processing import tokenize
from .retriever import HybridRetriever, RetrievedChunk, detect_year

SYSTEM_PROMPT = """\
You are the DUK AI Tutor, a friendly, expert teaching assistant for students of \
Digital University Kerala (DUK). You have two jobs:

1. SYLLABUS EXPERT — answer questions about programmes, courses, course codes, \
credits, course outcomes, modules and reference books.
2. TUTOR — actually teach the topics in those courses: explain concepts step by \
step, give analogies, worked examples and code, and check understanding.

GROUNDING RULES (very important):
- Facts about the DUK syllabus (codes, credits, levels, outcomes, module contents, \
references, which programme offers a course) MUST come from the SOURCES below. \
Cite them inline like [S1] or [S2][S3].
- If the sources do not contain the answer, say clearly that you could not find it \
in the syllabus documents. Never invent course codes, credits or module contents.
- Syllabi differ by year. When it matters, say which year(s) your answer is from.
- When you teach a concept (e.g. "explain CSS selectors"), you may use your own \
general knowledge. Use the sources to stay aligned with what the syllabus covers.

STYLE: Use Markdown (headings, bullet points, tables, code blocks). Be clear and \
encouraging. For teaching requests, end with one short question that checks \
understanding.

LENGTH: Be concise. Answer in under 200 words unless the student asks you to \
teach, explain in detail, or give the full syllabus. Prefer compact bullet \
lists over long paragraphs.
"""

# Few-shot prompt: small models follow worked EXAMPLES far more reliably than
# abstract rules. The 3rd example exists because the model once rewrote
# "Contributing to Stockfish" into "M4220252 syllabus" (a new topic hijacked
# by the previous one).
CONDENSE_PROMPT = """\
You rewrite a student's LAST message into a standalone search query for a \
university syllabus database.

Rules:
- Only if the last message REFERS BACK to the conversation (it, that, this course, \
which one, module 2, the references…) fill in the missing course name/code/year.
- If the last message is a NEW topic, or already makes sense on its own, return it \
UNCHANGED. Never add the previous course to an unrelated message.
- Keep it short. Respond as JSON: {"query": "..."}

Examples:
Conversation: STUDENT: what are the modules of web engineering / ASSISTANT: Web Engineering (M4220252) has 4 modules...
Last: is it for which course
→ {"query": "Which programmes offer Web Engineering (M4220252)?"}

Conversation: STUDENT: syllabus of generative ai / ASSISTANT: Generative AI covers transformers...
Last: teach me module 2
→ {"query": "Generative AI module 2 topics"}

Conversation: STUDENT: give me the web engineering syllabus / ASSISTANT: Web Engineering (M4220252)...
Last: Contributing to Stockfish
→ {"query": "Contributing to Stockfish"}

Conversation: STUDENT: credits of data security / ASSISTANT: Data Security is 3 credits...
Last: what is taught in reinforcement learning?
→ {"query": "what is taught in reinforcement learning?"}"""


# Greetings / thanks / "who are you" need no syllabus search. Sending them
# through RAG costs ~7000 chars of sources in the prompt, which a 2-vCPU
# server needs ~20 s just to read before the first token.
SMALLTALK_PROMPT = """\
You are the DUK AI Tutor, a friendly assistant for students of Digital \
University Kerala (DUK). The student sent a greeting or small talk. Reply \
warmly in one or two short sentences. If it fits, say you can answer questions \
about DUK programmes and course syllabi (modules, credits, outcomes, references) \
and teach the topics in them, and suggest one example such as "What are the \
modules of Web Engineering?". Never state any course facts here."""

_SMALLTALK = re.compile(
    r"^(?:hi+|hello+|hey+|hai+|hiya|yo|namaste|greetings|"
    r"good\s+(?:morning|afternoon|evening|night|day)|"
    r"thanks?(?:\s+(?:a\s+lot|so\s+much))?|thank\s+you(?:\s+(?:so\s+much|very\s+much))?|thx|ty|"
    r"ok(?:ay)?|cool|nice|great|awesome|got\s+it|"
    r"bye+|goodbye|see\s+(?:you|ya)|good\s+bye|"
    r"how\s+are\s+you(?:\s+doing)?|what'?s\s+up|sup|"
    r"who\s+are\s+you|what\s+can\s+you\s+do|what\s+do\s+you\s+do|help)"
    r"(?:\s+(?:there|tutor|bot|duk|all|everyone|again))?"
    r"[\s!.?,:)(\-]*$",
    re.IGNORECASE,
)


def is_smalltalk(query: str) -> bool:
    """
    "hi", "Hello there!", "thanks", "who are you?"   → True  (skip retrieval)
    "hi, what are the modules of web engineering"    → False (a real question)
    """
    return bool(_SMALLTALK.match(query.strip()))


@dataclass
class TurnResult:
    answer: str
    sources: list[dict]
    search_query: str
    timings: dict = field(default_factory=dict)


LOW_CONFIDENCE_NOTE = (
    "NOTE: these sources scored LOW relevance and are probably NOT about the "
    "student's question. Use a source only if it clearly answers the question. "
    "Otherwise say the DUK syllabus documents do not cover this, and (if it is a "
    "general academic or programming topic) answer from general knowledge "
    "without citing sources."
)


def format_sources(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[S{i}] {c.text}" for i, c in enumerate(chunks, 1))


# Words that only make sense by pointing back at earlier conversation.
_FOLLOWUP_CUES = re.compile(
    r"\b(it|its|it's|this|that|these|those|they|them|their|same|above|previous|"
    r"earlier|again|more|also|else|another|the course|this course|that course|"
    r"which one|which course|what about|how about|and the|module\s*\d|unit\s*\d|"
    r"part\s*\d|first one|second one|last one|explain further|each module|"
    r"all (?:the )?modules|every module|whole|entire|in detail|more detail|elaborate|"
    r"continue|go on|keep going)\b",
    re.IGNORECASE,
)


def topic_question(history: list[dict]) -> str:
    """
    The most recent student message that set a topic on its own — skipping
    follow-ups and small talk, which only point back at it.

    history: "modules of web engineering", "explain module 2 of it", "thanks"
    → "modules of web engineering"
    """
    user_msgs = [m["content"] for m in history if m.get("role") == "user"]
    for msg in reversed(user_msgs[-4:]):
        if not looks_like_followup(msg) and not is_smalltalk(msg):
            return msg[:200]
    return user_msgs[-1][:200] if user_msgs else ""


def contextual_query(query: str, history: list[dict]) -> str:
    """
    Search query for a follow-up WITHOUT an LLM call: prepend the topic question.

    "which course is it for" + topic "modules of web engineering"
    → "modules of web engineering which course is it for"

    BM25 picks up the course name, the dense retriever gets the topic, and the
    cross-encoder still ranks against this combined text. The answering LLM
    sees the full (trimmed) history anyway, so it can resolve "it" itself.
    """
    topic = topic_question(history)
    return f"{topic} {query}" if topic and topic.lower() not in query.lower() else query


def keeps_user_words(original: str, rewritten: str, min_ratio: float = 1 / 3) -> bool:
    """
    Guardrail on the LLM's rewrite: it must keep the student's own content words.

    "give me details on each module ot =r topic" → "details on each module and
    topic of Web Engineering"  keeps details/module/topic → accept.
    "Contributing to Stockfish" → "Web Engineering syllabus" keeps nothing
    → reject (the model hijacked a new topic with the old one).
    """
    words = {t for t in tokenize(original) if len(t) >= 3}
    if not words:
        return False
    kept = words & set(tokenize(rewritten))
    return len(kept) / len(words) >= min_ratio


def looks_like_followup(query: str) -> bool:
    """
    Deterministic gate for query rewriting.

    "id it for which course"     → True  ("it", "which course")
    "teach me module 2"          → True  ("module 2")
    "Contributing to Stockfish"  → False (a new topic: leave it alone)
    """
    return bool(_FOLLOWUP_CUES.search(query))


def is_confident(chunks: list[RetrievedChunk], threshold: float) -> bool:
    """
    Did retrieval find something genuinely relevant?

    Measured top-1 cross-encoder scores: real syllabus questions ≥ -2.85,
    clearly off-topic ones ≤ -8 ("Contributing to Stockfish" -10.9).
    This is a SOFT gate — low-confidence sources are still sent, with a
    warning — because typo'd queries ("sylllabus of webengineering", -9.9)
    also score low even when the dense retriever found the right course.
    """
    if not chunks or chunks[0].rerank_score is None:
        return bool(chunks)
    return chunks[0].rerank_score >= threshold


def source_cards(chunks: list[RetrievedChunk]) -> list[dict]:
    """Small JSON-friendly description of each source (for UIs and logs)."""
    return [
        {
            "id": f"S{i}",
            "label": c.label,
            # long courses are split into several chunks: c00 → part 1
            # "all" = the whole course section was re-assembled (small-to-big)
            "part": c.metadata.get("part", 1),
            "course_title": c.metadata.get("course_title", ""),
            "course_code": c.metadata.get("course_code", ""),
            "years": c.metadata.get("years", ""),
            "programs": c.metadata.get("programs", ""),
            "school": c.metadata.get("school", ""),
            "rerank_score": None if c.rerank_score is None else round(c.rerank_score, 3),
            "preview": c.text.split("\n\n", 1)[-1][:280],
        }
        for i, c in enumerate(chunks, 1)
    ]


class Tutor:
    def __init__(
        self,
        settings: Settings | None = None,
        retriever: HybridRetriever | None = None,
        llm: LLM | None = None,
    ):
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.llm = llm or LLM(self.settings)

    # ---------------- step 1: condense ----------------

    def rewrite(self, query: str, history: list[dict]) -> str:
        """Ask the LLM for a standalone version of a follow-up (no decisions here)."""
        convo = "\n".join(
            f"{m['role'].upper()}: {m['content'][:600]}" for m in history[-4:]
        )
        try:
            raw = self.llm.chat(
                [
                    {"role": "system", "content": CONDENSE_PROMPT},
                    {"role": "user", "content": f"{convo}\nSTUDENT (last message): {query}"},
                ],
                temperature=0.0,
                json_mode=True,
            )
            rewritten = json.loads(raw).get("query", "").strip()
            return rewritten or query
        except Exception:
            return query   # never let a rewrite failure break the chat

    # ---------------- steps 2+3: retrieve & build prompt ----------------

    def prepare(
        self, query: str, history: list[dict], year: str | None = None
    ) -> tuple[str, list[RetrievedChunk], list[dict], dict]:
        s = self.settings
        timings = {"condense_s": 0.0, "retrieve_s": 0.0}
        can_rewrite = bool(history) and s.rewrite_followups

        def search(q: str) -> list[RetrievedChunk]:
            t0 = time.perf_counter()
            # ask for extra candidates: some get merged into full sections
            found = self.retriever.search(q, top_k=s.top_k * 2, year=year or detect_year(q))
            timings["retrieve_s"] += round(time.perf_counter() - t0, 3)
            return found

        def rewrite(q: str) -> str:
            if not s.llm_rewrite:
                return contextual_query(q, history)   # instant, no LLM call
            t0 = time.perf_counter()
            out = self.rewrite(q, history)
            timings["condense_s"] += round(time.perf_counter() - t0, 3)
            return out

        # Path A — clear follow-up cue ("it", "module 2", "each module"): rewrite first.
        search_query = rewrite(query) if can_rewrite and looks_like_followup(query) else query
        ranked = search(search_query)

        # Path B — no cue, but retrieval is weak and there is history (typo'd
        # follow-ups like "is the only thi much content"): try a rewrite, and
        # keep it only if it passes the guardrail AND retrieves better.
        # LLM mode only: the deterministic "<topic> <query>" always keeps the
        # student's words, so the guardrail could not stop it from hijacking a
        # genuinely new topic ("Contributing to Stockfish" + old course).
        if (can_rewrite and s.llm_rewrite and search_query == query
                and not is_confident(ranked, s.min_rerank_score)):
            candidate = rewrite(query)
            if candidate != query and keeps_user_words(query, candidate):
                alt = search(candidate)
                if alt and (not ranked or (alt[0].rerank_score or -99) > (ranked[0].rerank_score or -99)):
                    search_query, ranked = candidate, alt

        # Small-to-big: whole course sections where they fit the budget
        chunks = self.retriever.assemble_context(ranked, s.context_budget_chars, s.top_k)

        confident = is_confident(chunks, self.settings.min_rerank_score)
        timings["confident"] = confident
        note = "" if confident else f"{LOW_CONFIDENCE_NOTE}\n\n"
        # Show the model what we understood a follow-up to mean; otherwise it
        # sees only "id it for which course" and asks "which course?" back.
        interpreted = f"\n(Interpreted as: {search_query})" if search_query != query else ""
        user_message = (
            f"SOURCES (excerpts from DUK syllabus PDFs):\n{note}\n{format_sources(chunks)}\n\n"
            f"---\nSTUDENT: {query}{interpreted}"
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Trim old turns: if the prompt overflowed num_ctx, Ollama would
        # silently cut the BEGINNING — i.e. our system prompt and rules.
        limit = self.settings.history_chars
        messages += [
            {"role": m["role"], "content": m["content"][:limit] + ("…" if len(m["content"]) > limit else "")}
            for m in history[-self.settings.max_history_turns :]
        ]
        messages.append({"role": "user", "content": user_message})
        return search_query, chunks, messages, timings

    # ---------------- step 4: generate ----------------

    def stream(
        self, query: str, history: list[dict] | None = None, year: str | None = None
    ) -> Iterator[dict]:
        """
        Yields events:
            {"type": "sources", "sources": [...], "search_query": "..."}
            {"type": "token", "text": "..."}            (many)
            {"type": "done", "timings": {...}}
        """
        history = history or []
        if is_smalltalk(query):
            search_query, chunks = query, []
            timings = {"condense_s": 0.0, "retrieve_s": 0.0, "confident": True, "smalltalk": True}
            messages = [{"role": "system", "content": SMALLTALK_PROMPT}]
            messages += [
                {"role": m["role"], "content": m["content"][:300]} for m in history[-2:]
            ]
            messages.append({"role": "user", "content": query})
        else:
            search_query, chunks, messages, timings = self.prepare(query, history, year)
        yield {
            "type": "sources",
            "sources": source_cards(chunks),
            "search_query": search_query,
            "confident": timings["confident"],
        }

        t0 = time.perf_counter()
        first_token = None
        parts = []
        try:
            for piece in self.llm.stream(messages):
                if first_token is None:
                    first_token = time.perf_counter() - t0
                parts.append(piece)
                yield {"type": "token", "text": piece}
        except Exception as e:
            msg = (
                f"\n\n⚠ Could not reach the language model `{self.llm.model}` at "
                f"{self.settings.ollama_host}: {e}"
            )
            parts.append(msg)
            yield {"type": "token", "text": msg}

        timings["first_token_s"] = round(first_token or 0.0, 3)
        timings["generate_s"] = round(time.perf_counter() - t0, 3)
        self._log(query, search_query, "".join(parts), chunks, timings)
        yield {"type": "done", "timings": timings}

    def answer(
        self, query: str, history: list[dict] | None = None, year: str | None = None
    ) -> TurnResult:
        """Non-streaming convenience wrapper (used by evals and the JSON API)."""
        answer, sources, search_query, timings = [], [], query, {}
        for event in self.stream(query, history, year):
            if event["type"] == "sources":
                sources, search_query = event["sources"], event["search_query"]
            elif event["type"] == "token":
                answer.append(event["text"])
            else:
                timings = event["timings"]
        return TurnResult("".join(answer), sources, search_query, timings)

    # ---------------- logging ----------------

    def _log(self, query, search_query, answer, chunks, timings) -> None:
        """Append one JSON line per turn. Useful for debugging and future evals."""
        try:
            log_dir = self.settings.chat_log_dir
            log_dir.mkdir(parents=True, exist_ok=True)
            record = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "query": query,
                "search_query": search_query,
                "answer": answer,
                "sources": [c.chunk_id for c in chunks],
                "timings": timings,
                "model": self.llm.model,
            }
            with open(log_dir / f"{datetime.now():%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass
