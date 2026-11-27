"""
Production feature tests:
    1. Gemini-style user auth (guest upgrade, login merge, cross-user isolation)
    2. Conversation CRUD (pin, rename, search, delete, regenerate, feedback)
    3. Stateful 4-mode Turn Router (smalltalk, reused_pinned, delta, fresh)
    4. Two-tier LRU Retrieval Cache (exact normalized + semantic cosine)
    5. Exact course-code extraction + MMR diversification
    6. Zero-redundancy multi-turn Tutor flow (verifies search_calls NEVER repeats!)
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from duk_tutor.api import create_app
from duk_tutor.cache import RetrievalCache, normalize_query
from duk_tutor.config import Settings
from duk_tutor.db import ChatStore, ConversationState
from duk_tutor.retriever import RetrievedChunk, extract_course_codes, mmr_diversify
from duk_tutor.router import route_turn
from duk_tutor.tutor import Tutor, TurnResult, auto_title, build_rolling_summary, is_smalltalk, should_pin_course


# ---------------- helpers ----------------

def _chunk(sid: str, title: str, code: str, text: str, score: float = 4.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{sid}-c00",
        text=f"Course: {title} ({code})\n\n{text}",
        metadata={
            "section_id": sid,
            "course_title": title,
            "course_code": code,
            "years": "2025",
            "programs": "MSc CS",
            "part": "all",
        },
        rrf_score=0.03,
        rerank_score=score,
    )


class CountingFakeRetriever:
    """Counts every actual search call so we can assert zero redundant retrieval."""

    def __init__(self):
        self.ids = ["web-c00", "sec-c00", "ml-c00"]
        self.years = ["2025", "2026"]
        self.cache = RetrievalCache()
        self.search_calls: list[tuple[str, set[str] | None]] = []
        self.sections = {
            "sec_web": _chunk("sec_web", "Web Engineering", "M4220252", "Module 1 HTTP. Module 2 CSS & JS. Module 3 Patterns. Module 4 Django."),
            "sec_sec": _chunk("sec_sec", "Data Security", "M4220301", "Module 1 Cryptography. Module 2 Zero Trust. Module 3 GDPR."),
            "sec_ml": _chunk("sec_ml", "Machine Learning", "M4220105", "Module 1 Regression. Module 2 Trees. Module 3 Neural Nets."),
        }

    def get_sections_by_ids(self, section_ids: list[str]) -> list[RetrievedChunk]:
        return [self.sections[s] for s in section_ids if s in self.sections]

    def assemble_context(self, ranked, budget_chars, max_sources):
        return ranked[:max_sources]

    def search_with_meta(self, query, top_k=4, year=None, rerank=True, exclude_section_ids=None, use_cache=True):
        self.search_calls.append((query, set(exclude_section_ids) if exclude_section_ids else None))
        q = query.lower()
        ordered = []
        if "security" in q or "crypto" in q:
            ordered = [self.sections["sec_sec"], self.sections["sec_web"], self.sections["sec_ml"]]
        elif "machine" in q or "ml" in q:
            ordered = [self.sections["sec_ml"], self.sections["sec_web"], self.sections["sec_sec"]]
        else:
            ordered = [self.sections["sec_web"], self.sections["sec_ml"], self.sections["sec_sec"]]

        if exclude_section_ids:
            ordered = [c for c in ordered if c.metadata["section_id"] not in exclude_section_ids]
        return ordered[:top_k], "fresh"


class FakeLLM:
    model = "fake-llama3.2"

    def is_available(self):
        return True

    def stream(self, messages, temperature=None, cancel_event=None):
        yield "Here is the answer based on the syllabus [S1]."


# ---------------- 1. Router & Zero-Redundancy Retrieval ----------------

def test_router_reuses_pinned_and_avoids_redundant_search():
    state = ConversationState(
        conversation_id="c1",
        active_section_ids=["sec_web"],
        seen_section_ids=["sec_web"],
        active_course="Web Engineering",
    )

    # Follow-up on active course -> 0 ms reuse!
    d1 = route_turn("Explain module 2 of it", state, is_smalltalk_fn=is_smalltalk)
    assert d1.mode == "reused_pinned"
    assert d1.reuse_section_ids == ["sec_web"]

    d2 = route_turn("Give me 5 practice questions on module 2", state, is_smalltalk_fn=is_smalltalk)
    assert d2.mode == "reused_pinned"

    # Comparison -> delta keeping pinned + excluding active from new search
    d3 = route_turn("Compare it with Data Security", state, is_smalltalk_fn=is_smalltalk)
    assert d3.mode == "delta"
    assert d3.keep_pinned_on_delta is True
    assert d3.reuse_section_ids == ["sec_web"]
    assert "sec_web" in d3.exclude_section_ids
    assert "Data Security" in d3.search_query

    # Novelty "other courses" -> delta excluding ALL seen sections
    d4 = route_turn("What other courses cover web development?", state, is_smalltalk_fn=is_smalltalk)
    assert d4.mode == "delta"
    assert d4.keep_pinned_on_delta is False
    assert "sec_web" in d4.exclude_section_ids

    # Brand new topic -> fresh search (never hijacked by old course!)
    d5 = route_turn("What is taught in Reinforcement Learning?", state, is_smalltalk_fn=is_smalltalk)
    assert d5.mode == "fresh"

    # Real-world typo'd ordinal follow-up ("can you tech me the first module first topic in depth")
    big_data_state = ConversationState(
        conversation_id="c2",
        active_section_ids=["sec_bd"],
        seen_section_ids=["sec_bd"],
        active_course="Big Data Technologies & Cloud Computing",
    )
    bd_text = [
        "Big Data Technologies & Cloud Computing (M3220322)\n\n"
        "Module 1: Introducing Apache Spark, Spark Cluster, RDD, Lazy Operation, Caching, Spark SQL."
    ]
    d_ord = route_turn(
        "can you tech me the first module first topic in depth",
        big_data_state,
        is_smalltalk_fn=is_smalltalk,
        active_texts=bd_text,
    )
    assert d_ord.mode == "reused_pinned"
    assert d_ord.reuse_section_ids == ["sec_bd"]

    # Topic grounded directly inside the pinned section -> reused_pinned (0 ms!)
    d_grounded = route_turn(
        "explain Apache Spark RDD lazy operation",
        big_data_state,
        is_smalltalk_fn=is_smalltalk,
        active_texts=bd_text,
    )
    assert d_grounded.mode == "reused_pinned"

    # Explicit request for a DIFFERENT course -> MUST switch to fresh!
    d_switch = route_turn(
        "give me the syllabus of Data Security",
        big_data_state,
        is_smalltalk_fn=is_smalltalk,
        active_texts=bd_text,
    )
    assert d_switch.mode == "fresh"

    # Smalltalk -> skipped
    d6 = route_turn("thanks!", state, is_smalltalk_fn=is_smalltalk)
    assert d6.mode == "smalltalk"


def test_stateful_tutor_never_repeats_retrieval_on_followups():
    retriever = CountingFakeRetriever()
    tutor = Tutor(settings=Settings(), retriever=retriever, llm=FakeLLM())
    state = ConversationState(conversation_id="conv-1")
    history = []

    # Turn 1: Fresh search -> 1 search call, pins Web Engineering
    r1 = tutor.answer("Give me the Web Engineering syllabus", history, state=state)
    assert len(retriever.search_calls) == 1
    assert r1.timings["retrieval_mode"] == "fresh"
    assert state.active_course == "Web Engineering"
    assert "sec_web" in state.active_section_ids
    history.extend([{"role": "user", "content": "Give me the Web Engineering syllabus"},
                    {"role": "assistant", "content": r1.answer}])

    # Turn 2: Follow-up -> ZERO new search calls!
    r2 = tutor.answer("Explain module 2 in detail", history, state=state)
    assert len(retriever.search_calls) == 1
    assert r2.timings["retrieval_mode"] == "reused_pinned"
    assert r2.sources[0]["course_title"] == "Web Engineering"
    history.extend([{"role": "user", "content": "Explain module 2 in detail"},
                    {"role": "assistant", "content": r2.answer}])

    # Turn 3: Quiz follow-up -> STILL ZERO new search calls!
    r3 = tutor.answer("Give me 5 practice questions", history, state=state)
    assert len(retriever.search_calls) == 1
    assert r3.timings["retrieval_mode"] == "reused_pinned"

    # Turn 4: Comparison -> Delta search fetches ONLY Data Security, keeps Web Engineering pinned!
    r4 = tutor.answer("Compare it with Data Security", history, state=state)
    assert len(retriever.search_calls) == 2
    assert r4.timings["retrieval_mode"] == "delta"
    _, excluded = retriever.search_calls[-1]
    assert "sec_web" in excluded
    titles = [s["course_title"] for s in r4.sources]
    assert "Web Engineering" in titles and "Data Security" in titles


# ---------------- 2. Two-Tier Cache, Course Codes & MMR ----------------

def test_two_tier_retrieval_cache_exact_and_semantic():
    cache = RetrievalCache(max_entries=2, semantic_threshold=0.95)
    assert normalize_query("  Web Engineering Syllabus?! ") == "web engineering syllabus"

    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_near = np.array([0.99, 0.14, 0.0], dtype=np.float32)
    v_near /= np.linalg.norm(v_near)
    v_far = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    cache.put("Web Engineering syllabus?", ["doc1"], year="2025", embedding=v1)

    # Exact hit (normalized punctuation/case)
    assert cache.get_exact("web engineering syllabus", year="2025") == ["doc1"]
    # Different year must NOT collide
    assert cache.get_exact("web engineering syllabus", year="2026") is None
    # Semantic hit (>= 0.95 cosine)
    assert cache.get_semantic(v_near, year="2025") == ["doc1"]
    # Unrelated vector misses
    assert cache.get_semantic(v_far, year="2025") is None

    # LRU eviction at max_entries=2
    cache.put("q2", ["doc2"])
    cache.put("q3", ["doc3"])
    assert cache.stats()["size"] == 2


def test_extract_course_codes_and_mmr_diversification():
    assert extract_course_codes("syllabus of M4220252 and CO1") == ["M4220252"]
    assert extract_course_codes("compare CS301 with AI502B") == ["CS301", "AI502B"]

    c1 = _chunk("s1", "Web Eng", "M1", "http css html javascript django patterns", score=5.0)
    c2 = _chunk("s2", "Web Eng Copy", "M2", "http css html javascript django patterns", score=4.9)
    c3 = _chunk("s3", "Data Security", "M3", "cryptography aes rsa tls zero trust gdpr", score=4.5)
    picked = mmr_diversify([c1, c2, c3], top_k=2, lambda_param=0.6)
    assert picked[0].chunk_id == c1.chunk_id
    # MMR chooses the diverse Data Security chunk over the near-duplicate copy
    assert picked[1].chunk_id == c3.chunk_id


def test_rolling_summary_and_auto_title():
    history = [
        {"role": "user", "content": "What are the modules of Web Engineering?"},
        {"role": "assistant", "content": "Web Engineering has 4 modules covering HTTP, CSS, JS, and Django. More details follow."},
        {"role": "user", "content": "Explain module 1"},
        {"role": "assistant", "content": "Module 1 covers HTTP and web architecture."},
        {"role": "user", "content": "Explain module 2"},
        {"role": "assistant", "content": "Module 2 covers CSS and JS."},
    ]
    summary, count = build_rolling_summary(history, recent_window=4)
    assert count == 2
    assert "Web Engineering" in summary
    assert auto_title("What are the modules of Web Engineering?", "Web Engineering") == "Web Engineering · Modules"


def test_title_verified_pinning_blocks_false_positive_and_preserves_last_assistant_turn():
    ds_chunk = _chunk("sec_sec", "Data Security", "M5221256", "Module 3 mentions blockchain.")
    bd_chunk = _chunk("sec_bd", "Big Data Technologies & Cloud Computing", "M3220322", "Module 1 Spark.")
    web_chunk = _chunk("sec_web", "Web Engineering", "M4220252", "Module 1 HTTP.")

    # Exact & typo'd course matches SHOULD pin
    assert should_pin_course("Give me the Web Engineering syllabus", web_chunk) is True
    assert should_pin_course("details of M4220252", web_chunk) is True
    assert should_pin_course("iwant to get big data technolies syllabus cotnent", bd_chunk) is True

    # Fallback / unrelated course title MUST NOT falsely pin!
    assert should_pin_course("syllabus of blockchain in cyber security", ds_chunk) is False
    assert should_pin_course("teach me CSS selectors", web_chunk) is False

    # End-to-end check: Turn 1 ("blockchain in cyber security") must NOT pin Data Security,
    # and Turn 2 ("teach me each of it") must receive > 400 chars of Turn 1's assistant reply!
    retriever = CountingFakeRetriever()
    captured_messages = []

    class CapturingLLM(FakeLLM):
        def stream(self, messages, temperature=None, cancel_event=None):
            captured_messages.append(messages)
            yield "Module 1: Intro. " * 60   # ~1020 chars (> 400 history_chars!)

    tutor = Tutor(settings=Settings(), retriever=retriever, llm=CapturingLLM())
    state = ConversationState(conversation_id="conv-bc")
    r1 = tutor.answer("syllabus of blockchain in cyber security", [], state=state)
    assert state.active_course == ""
    assert state.active_section_ids == []

    history = [
        {"role": "user", "content": "syllabus of blockchain in cyber security"},
        {"role": "assistant", "content": r1.answer},
    ]
    tutor.answer("teach me each of it", history, state=state)
    # Turn 2 must preserve the full ~1020-char prior assistant response (not chopped at 400!)
    prev_asst = [m for m in captured_messages[-1] if m["role"] == "assistant"][-1]["content"]
    assert len(prev_asst) > 900


def test_gemini_payload_conversion_and_thought_filtering():
    from duk_tutor.llm import _extract_gemini_text, _to_gemini_payload

    payload = _to_gemini_payload(
        [
            {"role": "system", "content": "Rule 1"},
            {"role": "system", "content": "Rule 2"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Explain backprop"},
            {"role": "user", "content": "with code"},
        ],
        temperature=0.35,
        max_tokens=2048,
    )
    assert payload["system_instruction"]["parts"][0]["text"] == "Rule 1\n\nRule 2"
    # Consecutive user turns must be merged cleanly for Gemini REST API
    assert [c["role"] for c in payload["contents"]] == ["user", "model", "user"]
    assert "with code" in payload["contents"][-1]["parts"][0]["text"]

    # Thought parts must be skipped; visible answer text kept
    chunk = {
        "candidates": [{
            "content": {
                "parts": [
                    {"text": "internal chain of thought", "thought": True},
                    {"text": "Backpropagation computes gradients."},
                ]
            }
        }]
    }
    assert _extract_gemini_text(chunk) == "Backpropagation computes gradients."


def test_flywheel_tier_router_verifier_and_distillation_export(tmp_path):
    from duk_tutor.router import classify_model_tier
    from duk_tutor.verifier import verify_answer
    from finetune.export_distilled import export_distilled

    # 1. Cognitive controller tier routing
    assert classify_model_tier("hi!", retrieval_mode="smalltalk")[0] == "student"
    assert classify_model_tier("How many credits is Web Engineering?", retrieval_mode="fresh", confident=True)[0] == "student"
    assert classify_model_tier("Teach me backpropagation in depth with Python code", retrieval_mode="fresh")[0] == "teacher"
    assert classify_model_tier("Compare Web Engineering with Data Security", retrieval_mode="delta")[0] == "teacher"
    assert classify_model_tier("Unknown course xyz", retrieval_mode="fresh", confident=False)[0] == "teacher"

    # 2. Online Answer Verifier
    sources = [{"id": "S1", "label": "Web Engineering (M4220252) · 2025", "preview": "Module 1 HTTP. Module 2 CSS & JS. Credits: 3."}]
    src_texts = ["Course: Web Engineering (M4220252)\n\nCredits: 3. Module 1 HTTP. Module 2 CSS & JavaScript."]

    good = verify_answer(
        query="What are the modules of Web Engineering?",
        answer="### Web Engineering (M4220252)\n- **Module 1:** HTTP [S1]\n- **Module 2:** CSS & JavaScript [S1]\n- **Credits:** 3 [S1]",
        sources=sources,
        source_texts=src_texts,
        retrieval_mode="fresh",
        confident=True,
    )
    assert good.approved is True and good.score >= 0.85

    refusal = verify_answer(
        query="cyber security syllabus",
        answer="I can't help with this request.",
        sources=sources,
        source_texts=src_texts,
        retrieval_mode="fresh",
    )
    assert refusal.approved is False and refusal.score == 0.0 and "canned_refusal" in refusal.flags

    hallucinated_code = verify_answer(
        query="Web Engineering credits",
        answer="Web Engineering (M9999999) has 3 credits [S1].",
        sources=sources,
        source_texts=src_texts,
        retrieval_mode="fresh",
    )
    assert hallucinated_code.approved is False
    assert any(f.startswith("ungrounded_course_code") for f in hallucinated_code.flags)

    # 3. SQLite distillation store + human feedback + RAFT/ChatML export
    db_file = tmp_path / "flywheel.db"
    store = ChatStore(db_file)
    store.record_distillation_example(
        message_id="m1",
        conversation_id="c1",
        query="What are the modules of Web Engineering?",
        search_query="What are the modules of Web Engineering?",
        sources=sources,
        gold_chunk_id="web-c00",
        answer="### Web Engineering (M4220252)\n- **Module 1:** HTTP [S1]\n- **Module 2:** CSS [S1]",
        provider="gemini",
        model_name="gemini-3.1-flash-lite-preview",
        recommended_tier="teacher",
        retrieval_mode="fresh",
        verify_score=good.score,
        verify_breakdown=good.breakdown,
        flags=good.flags,
        approved=good.approved,
    )
    store.record_distillation_example(
        message_id="m2",
        conversation_id="c1",
        query="cyber security syllabus",
        search_query="cyber security syllabus",
        sources=sources,
        gold_chunk_id="",
        answer="I can't help with this request.",
        provider="ollama",
        model_name="llama3.2:1b",
        recommended_tier="teacher",
        retrieval_mode="fresh",
        verify_score=0.0,
        verify_breakdown=refusal.breakdown,
        flags=refusal.flags,
        approved=False,
    )

    stats = store.flywheel_stats()
    assert stats["total_evaluated"] == 2
    assert stats["gold_training_ready"] == 1
    assert stats["rejected_or_hard_negatives"] == 1

    # Export verified Teacher turns into RAFT + ChatML + hard negatives
    out_dir = tmp_path / "ft_out"
    exp = export_distilled(db_path=db_file, out_dir=out_dir)
    assert exp["gold_exported"] == 1 and exp["hard_negatives"] == 1
    qa_lines = (out_dir / "distilled_qa.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(qa_lines[0])["chunk_id"] == "web-c00"

    # Thumbs-down immediately disqualifies an example into hard negatives
    store.update_distillation_feedback("m1", -1)
    assert store.flywheel_stats()["gold_training_ready"] == 0


# ---------------- 3. Gemini-Style Auth, Persistence & Isolation ----------------

def test_auth_guest_upgrade_conversation_crud_and_user_isolation(tmp_path):
    db_file = tmp_path / "test_curriculens.db"
    retriever = CountingFakeRetriever()
    tutor = Tutor(settings=Settings(), retriever=retriever, llm=FakeLLM())
    app = create_app(tutor=tutor, db_path=db_file)

    with TestClient(app) as c1:
        # Auto-provisions guest via HttpOnly cookie
        me = c1.get("/api/auth/me").json()["user"]
        assert me["is_guest"] is True

        # Persisted chat Turn 1 + Turn 2 (verifies server-side history + pinned reuse!)
        r1 = c1.post("/api/chat", json={"message": "Web Engineering syllabus", "persist": True})
        assert r1.status_code == 200
        d1 = r1.json()
        conv_id = d1["conversation_id"]
        msg_id = d1["message_id"]
        assert conv_id and msg_id
        assert len(retriever.search_calls) == 1

        r2 = c1.post("/api/chat", json={"message": "Explain module 2 of it", "conversation_id": conv_id})
        assert r2.status_code == 200
        assert r2.json()["timings"]["retrieval_mode"] == "reused_pinned"
        assert len(retriever.search_calls) == 1   # ZERO redundant search!

        # Feedback works
        fb = c1.post(f"/api/messages/{msg_id}/feedback", json={"feedback": 1, "note": "Clear!"})
        assert fb.status_code == 200 and fb.json()["feedback"] == 1

        # Pin, rename, and search conversation
        assert c1.patch(f"/api/conversations/{conv_id}", json={"is_pinned": True, "title": "My Web Eng Notes"}).status_code == 200
        listed = c1.get("/api/conversations?q=Web").json()["conversations"]
        assert len(listed) == 1 and listed[0]["is_pinned"] is True and listed[0]["title"] == "My Web Eng Notes"

        # Register upgrades guest IN-PLACE — all chats remain intact!
        reg = c1.post("/api/auth/register", json={
            "email": "khais@duk.ac.in", "password": "securepassword", "display_name": "Khais",
        })
        assert reg.status_code == 200 and reg.json()["user"]["is_guest"] is False
        assert len(c1.get("/api/conversations").json()["conversations"]) == 1

        # Update profile
        prof = c1.patch("/api/auth/profile", json={"default_program": "MSc CS", "default_year": "2025"})
        assert prof.status_code == 200 and prof.json()["user"]["default_program"] == "MSc CS"

    # Separate browser (User 2) CANNOT see or delete User 1's conversation!
    with TestClient(app) as c2:
        c2.get("/api/auth/me")
        assert c2.get("/api/conversations").json()["conversations"] == []
        assert c2.get(f"/api/conversations/{conv_id}").status_code == 404
        assert c2.delete(f"/api/conversations/{conv_id}").status_code == 404

        # Logging into User 1's account on a second device syncs all conversations!
        login = c2.post("/api/auth/login", json={"email": "khais@duk.ac.in", "password": "securepassword"})
        assert login.status_code == 200
        synced = c2.get("/api/conversations").json()["conversations"]
        assert len(synced) == 1 and synced[0]["id"] == conv_id


def test_persisted_sse_stream_and_regenerate(tmp_path):
    db_file = tmp_path / "stream.db"
    retriever = CountingFakeRetriever()
    tutor = Tutor(settings=Settings(), retriever=retriever, llm=FakeLLM())
    app = create_app(tutor=tutor, db_path=db_file)

    with TestClient(app) as c:
        r = c.post("/api/chat/stream", json={"message": "Web Engineering syllabus", "persist": True})
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.text.split("\n\n") if line.startswith("data: ")]
        types = [e["type"] for e in events]
        assert types[0] == "meta"
        assert "sources" in types and "token" in types and types[-1] == "done"
        conv_id = events[0]["conversation_id"]
        assert events[-1]["assistant_message_id"]

        # Regenerate replaces the last assistant message cleanly without duplicating the user message
        r_regen = c.post("/api/chat/stream", json={
            "message": "Web Engineering syllabus", "conversation_id": conv_id, "regenerate": True,
        })
        assert r_regen.status_code == 200
        msgs = c.get(f"/api/conversations/{conv_id}").json()["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
