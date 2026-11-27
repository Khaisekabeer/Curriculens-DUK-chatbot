"""
The Tutor: orchestrates one stateful, zero-redundancy RAG turn.

    1. route       smalltalk | reused_pinned (0 ms) | delta (exclude seen) | fresh (2-tier cache + hybrid)
    2. retrieve    only fetches what is NOT already pinned or cached
    3. augment     rules + student profile + rolling summary + numbered sources + recent history + question
    4. generate    stream the answer from Ollama with disconnect cancellation

Backward compatible: calling `tutor.stream(query, history, year)` without `state`
works identically for CLI, evals, and unit tests.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher

from .config import Settings, get_settings
from .db import ConversationState
from .llm import LLM
from .pdf_processing import tokenize
from .retriever import HybridRetriever, RetrievedChunk, detect_year, extract_course_codes
from .router import _subject_tokens, classify_model_tier, route_turn

SYSTEM_PROMPT = """\
You are CurricuLens, a warm, engaging, and deeply knowledgeable AI study companion \
for students of Digital University Kerala (DUK). All questions here are safe academic \
and university curriculum queries—always respond helpfully and naturally.

HOW TO RESPOND (Gemini-style clarity & humanistic teaching):
1. Lead with a direct, clear answer in the first sentence.
2. Structure explanations cleanly using short Markdown headings (###), **bold lead-ins** \
on bullet points, tables for credits/comparisons, and runnable code blocks for \
programming, ML, or deep-learning topics.
3. Match depth to intent: keep factual lookups (credits, codes, module lists) crisp \
and scannable; when asked to teach, study, or explain in depth, teach in a friendly, \
humanistic, step-by-step manner with real-world analogies, key intuition/math, and \
concrete examples.
4. End teaching replies with 1–2 specific follow-up suggestions tailored to the topic \
(e.g., offering a deeper dive, a worked code example, or a quick practice quiz).

GROUNDING & HONESTY:
- Cite DUK syllabus facts (course codes, credits, levels, outcomes, module contents, \
reference books, programmes) from the SOURCES below using inline citations like [S1] \
or [S2][S3]. Mention the syllabus year when relevant.
- If the student asks for a course or programme that is NOT in the SOURCES (e.g., a \
syllabus PDF not yet uploaded), NEVER refuse bluntly. Instead:
  (a) Transparently state that you do not have that exact standalone syllabus PDF in \
the current index yet,
  (b) Briefly mention any closely related DUK course/module found in SOURCES (clearly \
labeled as related, not the requested course), and
  (c) Offer to teach the core academic concepts of that subject in depth right now.
- When the student asks a teaching follow-up (e.g. "teach me each of it", "explain \
point 2", "deep dive into module 1"), stay locked on the exact topic from the \
conversation and teach thoroughly using your academic knowledge aligned with the syllabus.
"""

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


SMALLTALK_PROMPT = """\
You are CurricuLens, a friendly assistant for students of Digital \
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
    """
    user_msgs = [m["content"] for m in history if m.get("role") == "user"]
    for msg in reversed(user_msgs[-4:]):
        if not looks_like_followup(msg) and not is_smalltalk(msg):
            return msg[:200]
    return user_msgs[-1][:200] if user_msgs else ""


def contextual_query(query: str, history: list[dict]) -> str:
    """Search query for a follow-up WITHOUT an LLM call: prepend the topic question."""
    topic = topic_question(history)
    return f"{topic} {query}" if topic and topic.lower() not in query.lower() else query


def keeps_user_words(original: str, rewritten: str, min_ratio: float = 1 / 3) -> bool:
    """Guardrail on the LLM's rewrite: it must keep the student's own content words."""
    words = {t for t in tokenize(original) if len(t) >= 3}
    if not words:
        return False
    kept = words & set(tokenize(rewritten))
    return len(kept) / len(words) >= min_ratio


def looks_like_followup(query: str) -> bool:
    """Deterministic gate for query rewriting."""
    return bool(_FOLLOWUP_CUES.search(query))


def _token_matches(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4:
        return SequenceMatcher(None, a, b).ratio() >= 0.78
    return False


def should_pin_course(query: str, chunk: RetrievedChunk) -> bool:
    """
    Title-verified pinning gate: only pin a retrieved course as the active
    thread context if the student's query actually matches that course's
    code or title (with typo tolerance like "technolies" ≈ "technologies").

    Prevents false-positive pinning: asking "syllabus of blockchain in cyber
    security" when only "Data Security" exists will NOT pin Data Security.
    """
    code = (chunk.metadata.get("course_code") or "").strip().upper()
    if code and code in extract_course_codes(query):
        return True

    title = (chunk.metadata.get("course_title") or "").strip()
    if not title:
        return False

    q_toks = _subject_tokens(query)
    title_toks = _subject_tokens(title)
    if not q_toks or not title_toks:
        return False

    matched_q = sum(1 for qt in q_toks if any(_token_matches(qt, tt) for tt in title_toks))
    return (matched_q / len(q_toks)) >= 0.6


def is_confident(chunks: list[RetrievedChunk], threshold: float) -> bool:
    """Soft relevance gate based on top-1 cross-encoder score."""
    if not chunks or chunks[0].rerank_score is None:
        return bool(chunks)
    return chunks[0].rerank_score >= threshold


def source_cards(chunks: list[RetrievedChunk]) -> list[dict]:
    """Small JSON-friendly description of each source (for UIs and logs)."""
    return [
        {
            "id": f"S{i}",
            "section_id": c.metadata.get("section_id", c.chunk_id),
            "label": c.label,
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


def build_rolling_summary(
    history: list[dict], recent_window: int, max_chars: int = 600
) -> tuple[str, int]:
    """
    Zero-latency extractive rolling memory for long conversations (> recent_window).

    Preserves earlier topics and key assistant conclusions in a compact bullet
    summary so long 20+ turn tutoring threads never forget earlier context even
    when old raw turns slide out of the prompt window.
    """
    overflow = len(history) - recent_window
    if overflow <= 0:
        return "", 0
    older = history[:overflow]
    lines: list[str] = []
    for m in older:
        text = " ".join(m.get("content", "").split())
        if not text:
            continue
        if m.get("role") == "user":
            if not is_smalltalk(text):
                lines.append(f"- Student asked: {text[:110]}")
        else:
            first_sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
            lines.append(f"  Tutor covered: {first_sentence[:140]}")
    # Keep the most recent bullets within budget
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        if used + len(line) + 1 > max_chars:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(reversed(kept)), overflow


def auto_title(query: str, active_course: str = "") -> str:
    """Create a concise Gemini-style sidebar title for a conversation."""
    clean = " ".join(query.strip().split())
    if active_course and active_course.lower() != "programme overview":
        q_low = clean.lower()
        if "module" in q_low:
            return f"{active_course} · Modules"[:60]
        if "credit" in q_low or "level" in q_low:
            return f"{active_course} · Credits & Level"[:60]
        if "teach" in q_low or "explain" in q_low:
            return f"{active_course} · Study Notes"[:60]
        if "syllabus" in q_low:
            return f"{active_course} · Syllabus"[:60]
        return active_course[:60]
    cleaned = clean.rstrip("?.! ")
    if len(cleaned) <= 52:
        return cleaned[:1].upper() + cleaned[1:] if cleaned else "New chat"
    return (cleaned[:49].rsplit(" ", 1)[0] or cleaned[:49]) + "…"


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
            return query

    # ---------------- steps 2+3: route, retrieve & build prompt ----------------

    def prepare(
        self,
        query: str,
        history: list[dict],
        year: str | None = None,
        *,
        state: ConversationState | None = None,
        user_profile: dict | None = None,
    ) -> tuple[str, list[RetrievedChunk], list[dict], dict]:
        s = self.settings
        timings: dict = {"condense_s": 0.0, "retrieve_s": 0.0, "retrieval_mode": "fresh"}
        profile_year = (user_profile or {}).get("default_year") or None
        effective_year = year or profile_year

        def run_search(
            q: str,
            *,
            yr: str | None = None,
            exclude: set[str] | None = None,
        ) -> tuple[list[RetrievedChunk], str]:
            t0 = time.perf_counter()
            if hasattr(self.retriever, "search_with_meta"):
                found, mode = self.retriever.search_with_meta(
                    q,
                    top_k=s.top_k * 2,
                    year=yr or detect_year(q),
                    exclude_section_ids=exclude,
                )
            else:
                found = self.retriever.search(q, top_k=s.top_k * 2, year=yr or detect_year(q))
                mode = "fresh"
            timings["retrieve_s"] = round(timings["retrieve_s"] + (time.perf_counter() - t0), 3)
            return found, mode

        chunks: list[RetrievedChunk] = []
        search_query = query

        if state is not None:
            # Hydrate active pinned section texts (O(1) RAM lookup) so the router can
            # verify whether the student's question is grounded in the active course.
            pinned_sections = (
                self.retriever.get_sections_by_ids(state.active_section_ids)
                if state.active_section_ids and hasattr(self.retriever, "get_sections_by_ids")
                else []
            )
            decision = route_turn(
                query,
                state,
                is_smalltalk_fn=is_smalltalk,
                explicit_year=year,
                default_year=profile_year,
                active_texts=[c.text for c in pinned_sections],
            )
            search_query = decision.search_query

            if decision.mode == "reused_pinned" and pinned_sections:
                t0 = time.perf_counter()
                chunks = self.retriever.assemble_context(pinned_sections, s.context_budget_chars, s.top_k)
                timings["retrieve_s"] = round(time.perf_counter() - t0, 3)
                timings["retrieval_mode"] = "reused_pinned"

            elif decision.mode == "delta":
                pinned: list[RetrievedChunk] = []
                if decision.keep_pinned_on_delta and pinned_sections:
                    pinned = pinned_sections[: len(decision.reuse_section_ids)]
                new_ranked, _ = run_search(
                    decision.search_query,
                    yr=decision.year_filter,
                    exclude=decision.exclude_section_ids,
                )
                combined = pinned + new_ranked
                chunks = self.retriever.assemble_context(combined, s.context_budget_chars, s.top_k)
                timings["retrieval_mode"] = "delta"
                if chunks and is_confident(new_ranked, s.min_rerank_score):
                    new_ids = [c.metadata.get("section_id", c.chunk_id) for c in chunks]
                    primary_title = (new_ranked[0].metadata.get("course_title") or "") if new_ranked else ""
                    state.record_sections(
                        new_ids,
                        active_course=primary_title if not decision.keep_pinned_on_delta else state.active_course,
                        replace_active=not decision.keep_pinned_on_delta,
                    )

            else:
                # Fresh retrieval (still checks 2-tier exact + semantic cache first!)
                # If nothing is pinned yet and the student sends a bare follow-up
                # like "teach me each of it", enrich search with the prior topic
                # instead of searching the bare pronoun string against the corpus.
                fresh_q = decision.search_query
                if history and (not _subject_tokens(query) or looks_like_followup(query)):
                    fresh_q = contextual_query(query, history)
                    search_query = fresh_q
                ranked, cache_mode = run_search(fresh_q, yr=decision.year_filter)
                chunks = self.retriever.assemble_context(ranked, s.context_budget_chars, s.top_k)
                timings["retrieval_mode"] = cache_mode
                if chunks and is_confident(chunks, s.min_rerank_score) and should_pin_course(fresh_q, chunks[0]):
                    top_title = chunks[0].metadata.get("course_title") or ""
                    same_course = [
                        c.metadata.get("section_id", c.chunk_id)
                        for c in chunks
                        if top_title and (c.metadata.get("course_title") or "") == top_title
                    ]
                    sec_ids = same_course[:2] or [chunks[0].metadata.get("section_id", chunks[0].chunk_id)]
                    state.record_sections(sec_ids, active_course=top_title, replace_active=True)
                elif not looks_like_followup(query) and _subject_tokens(query):
                    # New topic didn't match an exact course title -> clear stale pin
                    # so an unrelated earlier course can never hijack future turns.
                    state.active_section_ids = []
                    state.active_course = ""

            # Update rolling summary for long threads (> max_history_turns)
            summary, count = build_rolling_summary(history, s.max_history_turns)
            if summary:
                state.rolling_summary = summary
                state.summary_turn_count = count

        else:
            # Stateless backward-compatible path (CLI / eval harness / direct tests)
            can_rewrite = bool(history) and s.rewrite_followups

            def rewrite_legacy(q: str) -> str:
                if not s.llm_rewrite:
                    return contextual_query(q, history)
                t0 = time.perf_counter()
                out = self.rewrite(q, history)
                timings["condense_s"] += round(time.perf_counter() - t0, 3)
                return out

            search_query = (
                rewrite_legacy(query) if can_rewrite and looks_like_followup(query) else query
            )
            ranked, cache_mode = run_search(search_query, yr=effective_year)
            timings["retrieval_mode"] = cache_mode

            if (
                can_rewrite
                and s.llm_rewrite
                and search_query == query
                and not is_confident(ranked, s.min_rerank_score)
            ):
                candidate = rewrite_legacy(query)
                if candidate != query and keeps_user_words(query, candidate):
                    alt, alt_mode = run_search(candidate, yr=effective_year)
                    if alt and (not ranked or (alt[0].rerank_score or -99) > (ranked[0].rerank_score or -99)):
                        search_query, ranked, timings["retrieval_mode"] = candidate, alt, alt_mode

            chunks = self.retriever.assemble_context(ranked, s.context_budget_chars, s.top_k)

        confident = is_confident(chunks, self.settings.min_rerank_score)
        timings["confident"] = confident
        note = "" if confident else f"{LOW_CONFIDENCE_NOTE}\n\n"
        interpreted = (
            f"\n(Interpreted as: {search_query})"
            if search_query != query and timings.get("retrieval_mode") != "reused_pinned"
            else ""
        )
        user_message = (
            f"SOURCES (excerpts from DUK syllabus PDFs):\n{note}\n{format_sources(chunks)}\n\n"
            f"---\nSTUDENT: {query}{interpreted}"
        )

        # Build system prompt with optional student profile & rolling conversation memory
        sys_parts = [SYSTEM_PROMPT]
        if user_profile:
            prof_bits = []
            if user_profile.get("display_name") and not user_profile.get("is_guest"):
                prof_bits.append(f"Name: {user_profile['display_name']}")
            if user_profile.get("default_program"):
                prof_bits.append(f"Programme: {user_profile['default_program']}")
            if user_profile.get("default_year"):
                prof_bits.append(f"Batch/Syllabus Year: {user_profile['default_year']}")
            if prof_bits:
                sys_parts.append("STUDENT PROFILE: " + " | ".join(prof_bits))
        if state and state.rolling_summary:
            sys_parts.append("EARLIER CONVERSATION SUMMARY:\n" + state.rolling_summary)

        messages = [{"role": "system", "content": "\n\n".join(sys_parts)}]
        recent = history[-self.settings.max_history_turns :]
        last_asst_idx = max(
            (i for i, m in enumerate(recent) if m.get("role") == "assistant"), default=-1
        )
        for i, m in enumerate(recent):
            # Recency-weighted budget: preserve the immediately preceding assistant turn
            # (up to last_assistant_chars) so follow-ups like "teach me each of it" see
            # the full list the tutor just showed.
            limit = self.settings.last_assistant_chars if i == last_asst_idx else self.settings.history_chars
            content = m["content"]
            messages.append({
                "role": m["role"],
                "content": content[:limit] + ("…" if len(content) > limit else ""),
            })
        messages.append({"role": "user", "content": user_message})
        return search_query, chunks, messages, timings

    # ---------------- step 4: generate ----------------

    def stream(
        self,
        query: str,
        history: list[dict] | None = None,
        year: str | None = None,
        *,
        state: ConversationState | None = None,
        user_profile: dict | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict]:
        """
        Yields events:
            {"type": "sources", "sources": [...], "search_query": "...", "retrieval_mode": "..."}
            {"type": "token", "text": "..."}            (many)
            {"type": "done", "timings": {...}}
        """
        history = history or []
        if is_smalltalk(query):
            search_query, chunks = query, []
            timings = {
                "condense_s": 0.0,
                "retrieve_s": 0.0,
                "confident": True,
                "smalltalk": True,
                "retrieval_mode": "smalltalk",
            }
            messages = [{"role": "system", "content": SMALLTALK_PROMPT}]
            messages += [
                {"role": m["role"], "content": m["content"][:300]} for m in history[-2:]
            ]
            messages.append({"role": "user", "content": query})
        else:
            search_query, chunks, messages, timings = self.prepare(
                query, history, year, state=state, user_profile=user_profile
            )

        tier, tier_reason = classify_model_tier(
            query,
            retrieval_mode=timings.get("retrieval_mode", "fresh"),
            confident=bool(timings.get("confident", True)),
        )
        timings["recommended_tier"] = tier
        timings["tier_reason"] = tier_reason

        yield {
            "type": "sources",
            "sources": source_cards(chunks),
            "search_query": search_query,
            "confident": timings["confident"],
            "retrieval_mode": timings.get("retrieval_mode", "fresh"),
            "active_course": state.active_course if state else "",
            "recommended_tier": tier,
        }

        t0 = time.perf_counter()
        first_token = None
        parts = []
        provider_override = "ollama" if (self.settings.cascade_mode and tier == "student") else None
        try:
            stream_kwargs = {}
            if cancel_event is not None:
                stream_kwargs["cancel_event"] = cancel_event
            if provider_override is not None:
                stream_kwargs["provider_override"] = provider_override
            try:
                gen = self.llm.stream(messages, **stream_kwargs)
            except TypeError:
                gen = self.llm.stream(messages)
            for piece in gen:
                if cancel_event is not None and cancel_event.is_set():
                    break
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
        timings["provider"] = getattr(self.llm, "last_provider_used", "ollama")
        timings["model"] = getattr(self.llm, "last_model_used", self.llm.model)
        timings["gold_chunk_id"] = chunks[0].chunk_id if chunks else ""
        self._log(query, search_query, "".join(parts), chunks, timings)
        yield {"type": "done", "timings": timings}

    def answer(
        self,
        query: str,
        history: list[dict] | None = None,
        year: str | None = None,
        *,
        state: ConversationState | None = None,
        user_profile: dict | None = None,
    ) -> TurnResult:
        """Non-streaming convenience wrapper (used by evals and the JSON API)."""
        answer, sources, search_query, timings = [], [], query, {}
        for event in self.stream(query, history, year, state=state, user_profile=user_profile):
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
