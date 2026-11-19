from duk_tutor.pdf_processing import (
    SourceDocument,
    chunk_document,
    clean_text,
    sliding_window,
    split_into_sections,
    tokenize,
)

SAMPLE = """\
Programme overview text about the MSc.

Course Code Title of the course Credits Level Credit Split
Lecture-Lab- Seminar-Project
M4220252
Web Engineering
3
400
2-1-0-0

Course Outcomes
CO1 Summarize transmission protocols
Mapping of course outcomes with programme outcomes
PO1 PO2
CO1 1 3
Module Content 1 HTML5, CSS3 selectors

Course code Title of the course Credits Level Credit Split
Lecture-Lab- Seminar-Project
M4221251 Computational Neuroscience 3 400 2-1-0-0
Course Outcomes CO1 Analyze neurons. Module 1 Basics
"""


def test_clean_text_joins_lines_and_drops_co_po_table():
    text = clean_text(SAMPLE)
    assert "M4220252 Web Engineering 3 400" in text
    assert "[CO-PO mapping table omitted]" in text
    assert "PO1 PO2" not in text


def test_split_into_sections_finds_courses_case_insensitively():
    sections = split_into_sections(clean_text(SAMPLE))
    courses = [(s.course_code, s.course_title) for s in sections if s.course_title]
    assert courses == [
        ("M4220252", "Web Engineering"),
        ("M4221251", "Computational Neuroscience"),
    ]
    assert sections[0].course_title == ""          # overview section
    assert "Programme overview" in sections[0].text


def test_sliding_window_overlaps_and_covers_text():
    text = ". ".join(f"Sentence number {i}" for i in range(200))
    windows = sliding_window(text, size=300, overlap=50)
    assert all(len(w) <= 300 for w in windows)
    assert windows[0][:20] == text[:20]
    assert windows[-1].endswith(text[-10:])


def test_chunks_carry_contextual_header_and_year_flags():
    doc = SourceDocument(text=clean_text(SAMPLE), school="School of Digital Sciences",
                         programs=["MSc A", "MSc B"], years=["2025", "2026"])
    chunks = chunk_document(doc, size=1400, overlap=200)
    web = [c for c in chunks if c.metadata["course_title"] == "Web Engineering"][0]
    assert web.text.startswith("School: School of Digital Sciences")
    assert "Course: Web Engineering (M4220252)" in web.text
    assert web.metadata["year_2025"] is True and web.metadata["year_2026"] is True


def test_tokenize_keeps_codes_and_drops_punctuation_and_stopwords():
    assert tokenize("What is M4220252, the Web-Engineering course?") == [
        "m4220252", "web", "engineering", "course"
    ]
    assert "node.js" in tokenize("Intro to Node.js and HTML5")
    assert "html5" in tokenize("Intro to Node.js and HTML5")


def test_strip_page_number_only_touches_page_edges():
    from duk_tutor.pdf_processing import strip_page_number
    page = "35\nCourse Code Title\nM4220252\nWeb Engineering\n3\n400\n36"
    assert strip_page_number(page) == "Course Code Title\nM4220252\nWeb Engineering\n3\n400"
    # the credits "3" in the middle of the page must survive


def test_identical_sections_are_merged_but_changed_credits_are_not():
    from duk_tutor.pdf_processing import chunk_documents
    a = SourceDocument(text=clean_text(SAMPLE), school="S", programs=["MSc A"], years=["2026"])
    b = SourceDocument(text=clean_text(SAMPLE).replace("Web Engineering 3 400", "Web Engineering\n3 400"),
                       school="S", programs=["MSc B"], years=["2026"])          # whitespace-only change
    c = SourceDocument(text=clean_text(SAMPLE).replace("Web Engineering 3 400", "Web Engineering 4 400"),
                       school="S", programs=["MSc C"], years=["2027"])          # credits changed
    chunks = chunk_documents([a, b, c], size=1400, overlap=200)
    web = [ch for ch in chunks if ch.metadata["course_title"] == "Web Engineering"]
    assert len(web) == 2
    assert web[0].metadata["programs"] == "MSc A; MSc B"
    assert web[1].metadata["years"] == "2027"


def test_course_facts_are_named_in_the_header():
    doc = SourceDocument(text=clean_text(SAMPLE), school="S", programs=["MSc A"], years=["2026"])
    web = [c for c in chunk_document(doc, 1400, 200) if c.metadata["course_title"] == "Web Engineering"][0]
    # the raw row "Web Engineering 3 400 2-1-0-0" was misread by the LLM as "Credits: 400"
    assert "Credits: 3 · Level: 400 · Credit split: 2-1-0-0" in web.text
    assert web.metadata["part"] == 1 and web.metadata["n_parts"] == 1


def test_mark_modules_only_marks_numbers_in_sequence():
    from duk_tutor.pdf_processing import mark_modules

    body = ("Course Outcomes CO1 x Module Content 1 Design, HTML5 and 3 Credits worth "
            "2 Introduction to Java Script 3 Creational Patterns 4 Data Access with Django "
            "References : 1. Jackson")
    marked = mark_modules(body)
    assert "\nModule 1: Design, HTML5 and 3 Credits worth" in marked   # stray "3" left alone
    assert "\nModule 2: Introduction to Java Script" in marked
    assert "\nModule 4: Data Access with Django" in marked
    assert marked.rstrip().endswith("References : 1. Jackson")
