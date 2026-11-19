"""
Scrape placement-company images from the DUK placement page.

Companion to crawl.py: reuses its HTTP session (retries, polite User-Agent,
request delay) and URL helpers, so both crawlers behave the same way.

The placement page (https://duk.ac.in/academics/placement/) carries three
kinds of company images, told apart by their alt text:

    logo     -> "tcs logo", "federal bank logo"        (recruiter logo wall)
    placed   -> "Placed at TCS", "EY placement"        (student placement posters)
    event    -> "Connect with SunTec Business Solutions" (recruiter talks/drives)

Anything else (site logo, accessibility-widget flags, workshop posters) is skipped.

Output:
    data/placement_images/<category>/<company>.<ext>
    data/metadata/placement_images.json   (company, category, source URL, sha256, ...)

Usage:
    python crawl_placement_images.py                 # all categories
    python crawl_placement_images.py --only logo     # just the logo wall
"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from crawl import (
    METADATA_DIR,
    REQUEST_DELAY,
    clean_name,
    get_page,
    is_duk_url,
    session,
)


# ============================================================
# CONFIGURATION
# ============================================================

PLACEMENT_URL = "https://duk.ac.in/academics/placement/"

IMAGE_DIR = Path("data/placement_images")

METADATA_FILE = METADATA_DIR / "placement_images.json"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg")

# Real content-type -> extension (servers sometimes lie in the URL).
CONTENT_TYPE_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/svg+xml": ".svg",
}

# Order matters: first match wins. Each pattern captures the company name.
CATEGORY_PATTERNS = [
    ("logo",   re.compile(r"^(?P<company>.+?)\s+logo$", re.I)),
    ("placed", re.compile(r"^placed\s+at\s+(?P<company>.+)$", re.I)),
    ("placed", re.compile(r"^(?P<company>.+?)\s+placement$", re.I)),
    ("event",  re.compile(r"^connect\s+with\s+(?P<company>.+)$", re.I)),
]

# The university's own logo is also tagged "duk logo" — not a recruiter.
EXCLUDED_COMPANIES = {"duk", "digital university kerala"}


# ============================================================
# PARSING
# ============================================================

def classify(alt):
    """Return (category, company) from an <img> alt text, or (None, None)."""

    alt = re.sub(r"\s+", " ", (alt or "").strip())

    for category, pattern in CATEGORY_PATTERNS:
        match = pattern.match(alt)
        if match:
            # Alt text sometimes ends in noise: "Connect with TCS image".
            company = re.sub(r"\s+image$", "", match.group("company").strip(), flags=re.I)
            if company.lower() in EXCLUDED_COMPANIES:
                return None, None
            return category, company

    return None, None


def best_image_url(img, page_url):
    """
    Pick the highest-resolution source for an <img>.

    WordPress serves thumbnails in src (e.g. 7-819x1024.png) and lists the
    other sizes in srcset ("url 819w, url 1080w, ..."). Lazy-loaders put
    the real URL in data-src / data-srcset instead.
    """

    candidates = []

    for attr in ("srcset", "data-srcset"):
        for part in (img.get(attr) or "").split(","):
            bits = part.strip().split()
            if not bits:
                continue
            width = 0
            if len(bits) > 1 and bits[1].endswith("w"):
                try:
                    width = int(bits[1][:-1])
                except ValueError:
                    pass
            candidates.append((width, bits[0]))

    if candidates:
        candidates.sort(key=lambda c: c[0], reverse=True)
        return urljoin(page_url, candidates[0][1])

    src = img.get("data-src") or img.get("src")
    return urljoin(page_url, src) if src else None


def find_company_images(html, page_url):
    """Return a de-duplicated list of {company, category, url, alt} dicts."""

    soup = BeautifulSoup(html, "html.parser")

    found = []
    seen_urls = set()

    for img in soup.find_all("img"):

        category, company = classify(img.get("alt"))
        if not category:
            continue

        url = best_image_url(img, page_url)
        if not url or not is_duk_url(url):
            continue

        if not urlparse(url).path.lower().endswith(IMAGE_EXTENSIONS):
            continue

        if url in seen_urls:
            continue
        seen_urls.add(url)

        found.append({
            "company": company,
            "category": category,
            "url": url,
            "alt": img.get("alt", "").strip(),
        })

    return found


# ============================================================
# DOWNLOAD
# ============================================================

def unique_path(directory, stem, ext):
    """company.png, company_2.png, ... so two posters for one company both survive."""

    path = directory / f"{stem}{ext}"
    n = 2
    while path.exists():
        path = directory / f"{stem}_{n}{ext}"
        n += 1
    return path


def download_image(item, known_hashes):
    """Download one image; returns a metadata record or None on failure."""

    url = item["url"]

    try:
        print(f"[IMG] {item['category']:<6} {item['company']:<35} {url}")
        response = session.get(url, timeout=30)
        response.raise_for_status()
        time.sleep(REQUEST_DELAY)
    except Exception as e:
        print(f"[ERROR] {url} -> {e}")
        return None

    content = response.content
    content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()

    # Guard against HTML error pages served with a 200.
    if not content_type.startswith("image/"):
        print(f"[SKIP] not an image ({content_type or 'no content-type'}): {url}")
        return None

    sha256 = hashlib.sha256(content).hexdigest()

    # Same bytes already saved (e.g. "dat beat logo" == "data beat logo").
    if sha256 in known_hashes:
        print(f"[DUP]  same bytes as {known_hashes[sha256]}")
        return {**item, "file": known_hashes[sha256], "sha256": sha256,
                "bytes": len(content), "duplicate": True}

    ext = CONTENT_TYPE_EXT.get(content_type) or Path(urlparse(url).path).suffix.lower()

    directory = IMAGE_DIR / item["category"]
    directory.mkdir(parents=True, exist_ok=True)

    path = unique_path(directory, clean_name(item["company"].lower()), ext)
    path.write_bytes(content)

    file_str = path.as_posix()
    known_hashes[sha256] = file_str

    return {**item, "file": file_str, "sha256": sha256,
            "bytes": len(content), "content_type": content_type, "duplicate": False}


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--only",
        choices=["logo", "placed", "event"],
        action="append",
        help="Limit to one category (repeatable). Default: all.",
    )
    args = parser.parse_args()

    html = get_page(PLACEMENT_URL)
    if not html:
        raise SystemExit("Could not fetch the placement page.")

    items = find_company_images(html, PLACEMENT_URL)
    if args.only:
        items = [i for i in items if i["category"] in args.only]

    print(f"\nFound {len(items)} company images on {PLACEMENT_URL}\n")

    # Fresh run: clear old images so renamed/removed companies don't linger.
    for category in {i["category"] for i in items}:
        for old in (IMAGE_DIR / category).glob("*"):
            old.unlink()

    known_hashes = {}
    records = [r for r in (download_image(i, known_hashes) for i in items) if r]

    METADATA_FILE.write_text(json.dumps({
        "source_page": PLACEMENT_URL,
        "crawled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(records),
        "images": records,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    for category in ("logo", "placed", "event"):
        rows = [r for r in records if r["category"] == category and not r["duplicate"]]
        if rows:
            companies = sorted({r["company"] for r in rows}, key=str.lower)
            print(f"{category:<7} {len(rows):>3} files  ({', '.join(companies)})")
    print(f"\nFailed:   {len(items) - len(records)}")
    print(f"Images:   {IMAGE_DIR.resolve()}")
    print(f"Metadata: {METADATA_FILE.resolve()}")


if __name__ == "__main__":
    main()
