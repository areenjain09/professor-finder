"""Best-effort contact info extraction from public pages."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from config import MAX_CONTACT_PAGES, REQUEST_TIMEOUT

EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)

JUNK_EMAIL_SUFFIXES = (
    "@example.com",
    "@sentry.io",
    "@w3.org",
    "@schema.org",
    "@google.com",
    "@facebook.com",
    "@twitter.com",
)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ProfessorFinder/1.0 (contact lookup)"})


def _is_valid_email(email: str) -> bool:
    lowered = email.lower().strip()
    if any(lowered.endswith(suffix) for suffix in JUNK_EMAIL_SUFFIXES):
        return False
    if lowered.startswith("noreply@") or lowered.startswith("no-reply@"):
        return False
    return True


def extract_emails_from_text(text: str) -> list[str]:
    found = EMAIL_RE.findall(text or "")
    unique: list[str] = []
    seen: set[str] = set()
    for email in found:
        cleaned = email.strip().rstrip(".,;)")
        key = cleaned.lower()
        if key not in seen and _is_valid_email(cleaned):
            seen.add(key)
            unique.append(cleaned)
    return unique


def fetch_page_text(url: str) -> tuple[str, str]:
    """Return (html, visible_text) for a URL."""
    try:
        response = SESSION.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException:
        return "", ""

    html = response.text
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    return html, text


def find_links(html: str, base_url: str, keywords: list[str]) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        label = (anchor.get_text() or "").lower()
        href_lower = href.lower()
        if any(kw in label or kw in href_lower for kw in keywords):
            full = urljoin(base_url, href)
            if full.startswith("http"):
                links.append(full)
    return links


def lookup_orcid_pages(orcid_url: str) -> list[str]:
    if not orcid_url:
        return []
    pages = [orcid_url]
    _, text = fetch_page_text(orcid_url)
    # ORCID pages sometimes list personal/homepage URLs in plain text.
    for token in text.split():
        if token.startswith("http"):
            pages.append(token.rstrip(".,;)"))
    return list(dict.fromkeys(pages))[:MAX_CONTACT_PAGES]


def lookup_institution_search(name: str, institution: str) -> list[str]:
    """Build likely public profile URLs (best effort, no search API)."""
    if not name or not institution:
        return []
    slug_name = name.lower().replace(" ", "+")
    slug_inst = institution.lower().replace(" ", "+")
    return [
        f"https://scholar.google.com/scholar?q={slug_name}+{slug_inst}",
    ]


def find_contact_info(
    name: str,
    institution: str,
    orcid: str = "",
    seed_urls: list[str] | None = None,
) -> dict[str, Any]:
    """
    Try to recover public contact details.
    Returns emails, homepage candidates, and pages checked.
    """
    checked_pages: list[str] = []
    candidate_urls: list[str] = []

    if orcid:
        candidate_urls.extend(lookup_orcid_pages(orcid))

    if seed_urls:
        candidate_urls.extend(seed_urls)

    emails: list[str] = []
    homepages: list[str] = []

    for url in list(dict.fromkeys(candidate_urls))[:MAX_CONTACT_PAGES]:
        html, text = fetch_page_text(url)
        checked_pages.append(url)
        if not html:
            continue

        emails.extend(extract_emails_from_text(text))
        emails.extend(extract_emails_from_text(html))

        for link in find_links(html, url, ["home", "lab", "group", "personal", "website", "page"]):
            homepages.append(link)

    # Deduplicate
    emails = list(dict.fromkeys(emails))
    homepages = list(dict.fromkeys(homepages))

    # Follow one homepage for more emails
    for homepage in homepages[:2]:
        if homepage in checked_pages:
            continue
        html, text = fetch_page_text(homepage)
        checked_pages.append(homepage)
        emails.extend(extract_emails_from_text(text))
        emails.extend(extract_emails_from_text(html))

    emails = list(dict.fromkeys(emails))

    return {
        "emails": emails,
        "primary_email": emails[0] if emails else "",
        "homepages": homepages,
        "orcid": orcid,
        "institution": institution,
        "google_scholar_search": lookup_institution_search(name, institution)[0] if institution else "",
        "checked_pages": checked_pages,
        "contact_text": " ".join(checked_pages) + " " + " ".join(homepages),
    }
