import json
import re
import time
import hashlib
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://duk.ac.in"

SCHOOLS_URL = (
    "https://duk.ac.in/academics/schools/"
)

USER_AGENT = (
    "DUK-Syllabus-Research/1.0 "
    "(contact: techiva0@gmail.com)"
)

REQUEST_DELAY = 1.0

MAX_PAGES_PER_SCHOOL = 500


# ============================================================
# DIRECTORIES
# ============================================================

PDF_DIR = Path("data/pdfs")
METADATA_DIR = Path("data/metadata")
LOG_DIR = Path("data/logs")

PDF_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HTTP SESSION
# ============================================================

def create_session():

    session = requests.Session()

    retry = Retry(
        total=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )

    adapter = HTTPAdapter(
        max_retries=retry
    )

    session.mount(
        "https://",
        adapter
    )

    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": (
            "text/html,application/xhtml+xml,"
            "application/xml;q=0.9,*/*;q=0.8"
        ),
        "Accept-Encoding": "gzip, deflate",
    })

    return session


session = create_session()


# ============================================================
# HELPERS
# ============================================================

def normalize_url(url):

    url = urldefrag(url)[0]

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return None

    return url.rstrip("/")


def is_duk_url(url):

    if not url:
        return False

    parsed = urlparse(url)

    return parsed.netloc.lower() in {
        "duk.ac.in",
        "www.duk.ac.in",
    }


def is_pdf_url(url):

    if not url:
        return False

    path = urlparse(url).path.lower()

    return path.endswith(".pdf")


def clean_name(name):

    name = re.sub(
        r"[<>:\"/\\|?*]",
        "_",
        name
    )

    name = re.sub(
        r"\s+",
        "_",
        name.strip()
    )

    return name[:150] or "unknown"


def get_page(url):

    try:

        print(f"[PAGE] {url}")

        response = session.get(
            url,
            timeout=30
        )

        response.raise_for_status()

        time.sleep(REQUEST_DELAY)

        return response.text

    except Exception as e:

        print(
            f"[ERROR] {url} -> {e}"
        )

        return None


# ============================================================
# DISCOVER LINKS
# ============================================================

def extract_links(html, current_url):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    links = []

    for tag in soup.find_all("a"):

        href = tag.get("href")

        if not href:
            continue

        full_url = urljoin(
            current_url,
            href
        )

        full_url = normalize_url(
            full_url
        )

        if not full_url:
            continue

        if not is_duk_url(full_url):
            continue

        text = tag.get_text(
            " ",
            strip=True
        )

        links.append({
            "text": text,
            "url": full_url
        })

    return links


# ============================================================
# FIND SCHOOLS
# ============================================================

def discover_schools():

    html = get_page(
        SCHOOLS_URL
    )

    if not html:
        return []

    links = extract_links(
        html,
        SCHOOLS_URL
    )

    schools = {}

    for link in links:

        url = link["url"]

        parsed = urlparse(url)

        path = parsed.path.strip("/")

        parts = path.split("/")

        # We want:
        #
        # academics/schools/sods
        # academics/schools/socse
        #
        if (
            len(parts) == 3
            and parts[0] == "academics"
            and parts[1] == "schools"
        ):

            name = link["text"]

            if name:

                schools[url] = {
                    "name": name,
                    "url": url,
                }

    return list(
        schools.values()
    )


# ============================================================
# YEAR DETECTION
# ============================================================

YEAR_REGEX = re.compile(r"\b(20\d{2})\b")

def extract_year(text):
    if not text:
        return None
    match = YEAR_REGEX.search(text.strip())
    return int(match.group(1)) if match else None


# ============================================================
# FIND SYLLABUS LINKS
# ============================================================

def find_syllabus_links(
    html,
    current_url
):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    results = []

    for tag in soup.find_all("a"):

        href = tag.get("href")

        if not href:
            continue

        url = normalize_url(
            urljoin(
                current_url,
                href
            )
        )

        if not url:
            continue

        text = tag.get_text(
            " ",
            strip=True
        )

        year = extract_year(text) or extract_year(url)
        looks_like_syllabus = any(
            kw in f"{text} {url}".lower()
            for kw in ("syllabus", "curriculum", "scheme", "course-structure")
        )

        # Match either a year link OR any direct PDF mentioning syllabus/curriculum
        if year or (is_pdf_url(url) and looks_like_syllabus):
            results.append({
                "year": year or "latest",
                "url": url,
                "text": text,
            })

    return results


# ============================================================
# CHECK WHETHER PAGE CONTAINS SYLLABUS SECTION
# ============================================================

def page_contains_syllabus(
    html
):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    text = soup.get_text(
        " ",
        strip=True
    ).upper()

    return "SYLLABUS" in text


# ============================================================
# VALIDATE PDF
# ============================================================

def pdf_is_readable(content):

    # A "%PDF" header is not enough: one DUK file arrived with its binary
    # bytes mangled (UTF-8 replacement chars) and extracted 0 characters.
    # Only trust a PDF that actually yields text.
    import pymupdf

    pymupdf.TOOLS.mupdf_display_errors(False)

    try:

        with pymupdf.open(
            stream=content,
            filetype="pdf"
        ) as doc:

            text = "".join(
                page.get_text()
                for page in doc
            )

        return len(text.strip()) > 100

    except Exception:

        return False


# ============================================================
# DOWNLOAD PDF
# ============================================================

def download_pdf(
    url,
    school,
    program,
    year
):

    try:

        school_name = clean_name(
            school
        )

        program_name = clean_name(
            program
        )

        output_dir = (
            PDF_DIR
            / school_name
            / program_name
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = (
            f"{year}.pdf"
        )

        output_path = (
            output_dir
            / filename
        )

        if output_path.exists() and pdf_is_readable(
            output_path.read_bytes()
        ):

            print(
                f"[SKIP] {output_path}"
            )

            return {
                "status": "exists",
                "path": str(output_path)
            }

        print(
            f"[PDF] {year}: {url}"
        )

        response = session.get(
            url,
            timeout=120
        )

        response.raise_for_status()

        content_type = (
            response.headers
            .get("Content-Type", "")
            .lower()
        )

        content = response.content

        # Don't blindly trust .pdf extension.
        valid_pdf = (
            content.startswith(
                b"%PDF"
            )
            or "application/pdf"
            in content_type
        ) and pdf_is_readable(content)

        if not valid_pdf:

            print(
                f"[NOT PDF] {url}"
            )

            return {
                "status": "not_pdf",
                "url": url
            }

        output_path.write_bytes(
            content
        )

        print(
            f"[DOWNLOADED] {output_path}"
        )

        time.sleep(
            REQUEST_DELAY
        )

        return {
            "status": "downloaded",
            "path": str(output_path),
            "size_bytes": len(content)
        }

    except Exception as e:

        print(
            f"[DOWNLOAD ERROR] "
            f"{url} -> {e}"
        )

        return {
            "status": "error",
            "url": url,
            "error": str(e)
        }

PROGRAM_URL_HINTS = ("msc", "mtech", "mba", "phd", "pg-diploma", "syllabus", "programme", "program")

def is_allowed_school_page(next_path, school_path):
    slug = school_path.strip("/").split("/")[-1].lower()   # e.g. "socse"
    p = next_path.lower().rstrip("/")
    return (
        p.startswith(school_path.lower())
        or p == f"/{slug}"
        or p.startswith(f"/{slug}/")
    )
# ============================================================
# CRAWL ONE SCHOOL
# ============================================================

def crawl_school(
    school_name,
    school_url
):

    print("\n")
    print("=" * 80)
    print(
        f"SCHOOL: {school_name}"
    )
    print("=" * 80)

    visited = set()

    queue = [
        school_url
    ]

    documents = []

    while queue:

        if len(visited) >= MAX_PAGES_PER_SCHOOL:

            print(
                "[LIMIT] Maximum pages reached"
            )

            break

        current_url = queue.pop(0)

        current_url = normalize_url(
            current_url
        )

        if not current_url:
            continue

        if current_url in visited:
            continue

        # Stay inside this school's URL tree.
        #
        # Example:
        # /academics/schools/sods/...
        #
        school_path = urlparse(
            school_url
        ).path.rstrip("/") 

        current_path = urlparse(
            current_url
        ).path

        if not is_allowed_school_page(
            current_path,
            school_path
        ):

            continue

        visited.add(
            current_url
        )

        html = get_page(
            current_url
        )

        if not html:
            continue

        # ----------------------------------------------------
        # Detect syllabus page
        # ----------------------------------------------------

        has_syllabus = page_contains_syllabus(
            html
        )

        if has_syllabus:

            syllabus_links = (
                find_syllabus_links(
                    html,
                    current_url
                )
            )

            # Only keep links that are plausible
            # syllabus documents.
            #
            # A year link can point directly to
            # a PDF or another page.
            #
            for item in syllabus_links:

                year = item["year"]

                url = item["url"]

                # If year link itself is PDF
                if is_pdf_url(url):

                    program = (
                        BeautifulSoup(
                            html,
                            "html.parser"
                        ).title.get_text(
                            " ",
                            strip=True
                        )
                    )

                    result = download_pdf(
                        url,
                        school_name,
                        program,
                        year
                    )

                    documents.append({
                        "school": school_name,
                        "program": program,
                        "year": year,
                        "source_url": url,
                        "source_page": current_url,
                        "result": result
                    })

                else:

                    # The year may lead to another HTML
                    # page containing the PDF.
                    year_html = get_page(
                        url
                    )

                    if not year_html:
                        continue

                    year_pdf_links = []

                    soup = BeautifulSoup(
                        year_html,
                        "html.parser"
                    )

                    for a in soup.find_all("a"):

                        href = a.get("href")

                        if not href:
                            continue

                        candidate = normalize_url(
                            urljoin(
                                url,
                                href
                            )
                        )

                        if (
                            candidate
                            and is_pdf_url(candidate)
                        ):

                            year_pdf_links.append(
                                candidate
                            )

                    program = (
                        BeautifulSoup(
                            html,
                            "html.parser"
                        ).title.get_text(
                            " ",
                            strip=True
                        )
                    )

                    for pdf_url in set(
                        year_pdf_links
                    ):

                        result = download_pdf(
                            pdf_url,
                            school_name,
                            program,
                            year
                        )

                        documents.append({
                            "school": school_name,
                            "program": program,
                            "year": year,
                            "source_url": pdf_url,
                            "source_page": current_url,
                            "result": result
                        })

        # ----------------------------------------------------
        # Discover more pages
        # ----------------------------------------------------

        links = extract_links(
            html,
            current_url
        )

        for link in links:

            next_url = link["url"]

            if next_url in visited:
                continue

            next_path = urlparse(
                next_url
            ).path

            if is_allowed_school_page(
                next_path,
                school_path
            ):

                queue.append(
                    next_url
                )

    return {
        "school": school_name,
        "school_url": school_url,
        "pages_crawled": len(visited),
        "documents": documents
    }


# ============================================================
# SAVE JSON
# ============================================================

def save_json(
    filename,
    data
):

    path = (
        METADATA_DIR
        / filename
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"\nSaved metadata: {path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "DUK SYLLABUS CRAWLER"
    )

    print(
        "=" * 80
    )

    schools = discover_schools()

    print(
        f"\nDiscovered schools: "
        f"{len(schools)}"
    )

    for school in schools:

        print(
            f"  {school['name']}"
        )

    all_results = []

    for school in schools:

        result = crawl_school(
            school["name"],
            school["url"]
        )

        all_results.append(
            result
        )

    save_json(
        "crawl_results.json",
        all_results
    )

    print("\n")
    print("=" * 80)
    print("CRAWL COMPLETE")
    print("=" * 80)

    total_documents = sum(
        len(
            r["documents"]
        )
        for r in all_results
    )

    total_pages = sum(
        r["pages_crawled"]
        for r in all_results
    )

    print(
        f"Pages crawled: {total_pages}"
    )

    print(
        f"Documents found: "
        f"{total_documents}"
    )


if __name__ == "__main__":
    main()