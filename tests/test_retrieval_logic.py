from duk_tutor.retriever import detect_year, reciprocal_rank_fusion


def test_rrf_rewards_documents_ranked_well_in_both_lists():
    dense = ["a", "b", "c"]
    sparse = ["c", "a", "d"]
    scores = reciprocal_rank_fusion([dense, sparse], k=60)
    ranked = sorted(scores, key=scores.get, reverse=True)
    assert ranked[0] == "a"                 # rank 1 + rank 2
    assert ranked[1] == "c"                 # rank 3 + rank 1
    assert set(ranked) == {"a", "b", "c", "d"}
    assert abs(scores["a"] - (1 / 61 + 1 / 62)) < 1e-12


def test_detect_year_only_when_one_year_named():
    assert detect_year("modules of web engineering in the 2024 syllabus") == "2024"
    assert detect_year("compare 2023 and 2024") is None
    assert detect_year("what is web engineering") is None


def test_soft_confidence_gate():
    from duk_tutor.retriever import RetrievedChunk
    from duk_tutor.tutor import is_confident

    def chunk(score):
        return RetrievedChunk(chunk_id="x-c00", text="t", metadata={}, rerank_score=score)

    assert is_confident([chunk(5.2)], threshold=-6.0)            # real syllabus question
    assert is_confident([chunk(-2.85)], threshold=-6.0)          # weakest real one measured
    assert not is_confident([chunk(-10.9)], threshold=-6.0)      # "Contributing to Stockfish"
    assert not is_confident([], threshold=-6.0)


def test_followup_gate_rewrites_references_but_not_new_topics():
    from duk_tutor.tutor import looks_like_followup

    assert looks_like_followup("id it for which course")
    assert looks_like_followup("teach me module 2")
    assert looks_like_followup("what about the references?")
    assert not looks_like_followup("Contributing to Stockfish")
    assert not looks_like_followup("What is taught in Reinforcement Learning?")


def test_diversify_drops_same_course_part_year_but_keeps_other_years():
    from duk_tutor.retriever import RetrievedChunk, diversify

    def chunk(cid, years):
        return RetrievedChunk(chunk_id=cid, text="t",
                              metadata={"course_title": "Web Engineering", "years": years})

    shared, fintech, older = chunk("aaa-c00", "2026"), chunk("bbb-c00", "2026"), chunk("ccc-c00", "2025")
    assert diversify([shared, fintech, older]) == [shared, older]


def test_stitch_removes_sliding_window_overlap():
    from duk_tutor.retriever import stitch

    a = "Module 3 Design Patterns, Singleton Pattern, Builder Pattern, Dependency Injection"
    b = "Builder Pattern, Dependency Injection 4 Data Access with Django, CRUD"
    assert stitch(a, b) == a + " 4 Data Access with Django, CRUD"


def test_guardrail_rejects_hijacked_rewrites():
    from duk_tutor.tutor import keeps_user_words

    assert keeps_user_words("give me details on each module ot =r topic",
                            "details on each module and topic of Web Engineering")
    assert not keeps_user_words("Contributing to Stockfish", "Web Engineering (M4220252) Syllabus")


def test_fact_recall_is_case_and_hyphen_insensitive():
    from evals.evaluate import fact_recall

    recall, missing = fact_recall(["Zero-trust", "GDPR", "Kubernetes"], "zero trust networks and gdpr")
    assert missing == ["Kubernetes"] and abs(recall - 2 / 3) < 1e-9


def test_smalltalk_skips_retrieval_but_real_questions_do_not():
    from duk_tutor.tutor import is_smalltalk

    for msg in ["hi", "Hi!", "hello there", "hii", "Good morning", "thanks", "thank you so much!",
                "ok", "bye", "who are you?", "what can you do", "how are you"]:
        assert is_smalltalk(msg), msg
    for msg in ["hi, what are the modules of web engineering?", "help me with module 2",
                "thanks, now explain CSS selectors", "what is web engineering",
                "credits of data security", "ok so which programme offers it"]:
        assert not is_smalltalk(msg), msg


def test_followups_are_searched_with_the_topic_question_without_an_llm():
    from duk_tutor.tutor import contextual_query, topic_question

    history = [
        {"role": "user", "content": "what are the modules of web engineering"},
        {"role": "assistant", "content": "Web Engineering (M4220252) has 4 modules..."},
        {"role": "user", "content": "explain module 2 of it"},
        {"role": "assistant", "content": "Module 2 covers JavaScript..."},
        {"role": "user", "content": "thanks"},
        {"role": "assistant", "content": "You're welcome!"},
    ]
    # follow-ups and small talk are skipped when looking for the topic
    assert topic_question(history) == "what are the modules of web engineering"
    assert contextual_query("which course is it for", history) == (
        "what are the modules of web engineering which course is it for"
    )
    # no history → unchanged; topic already in the query → not duplicated
    assert contextual_query("which course is it for", []) == "which course is it for"
    assert contextual_query("what are the modules of web engineering", history[:2]) == (
        "what are the modules of web engineering"
    )
