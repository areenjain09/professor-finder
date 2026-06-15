"""Enrich OpenAlex author records with interests, heuristics, and metadata."""

from __future__ import annotations

import re
from typing import Any

from openalex_client import OpenAlexClient

HS_POSITIVE_KEYWORDS = [
    "high school",
    "high-school",
    "pre-college",
    "precollege",
    "outreach",
    "mentoring",
    "mentor",
    "research program",
    "summer research",
    "summer program",
    "youth",
    "k-12",
    "k12",
    "student researcher",
    "young researcher",
    "rsi",
    "primes",
    "spark",
    "simons",
    "questbridge",
    "undergraduate research",
    "high school student",
]

HS_NEGATIVE_KEYWORDS = [
    "do not contact high school",
    "not accepting high school",
    "no high school",
    "graduate students only",
    "phd students only",
    "not available for high school",
]


def _clean_id(openalex_id: str | None) -> str:
    if not openalex_id:
        return ""
    return openalex_id.split("/")[-1]


def _extract_institution(author: dict[str, Any]) -> str:
    institutions = author.get("last_known_institutions") or []
    if institutions:
        return institutions[0].get("display_name", "") or ""
    affiliations = author.get("affiliations") or []
    for affiliation in affiliations:
        institution = affiliation.get("institution") or {}
        name = institution.get("display_name")
        if name:
            return name
    return ""


def _extract_orcid(author: dict[str, Any]) -> str:
    orcid = author.get("orcid")
    if orcid:
        return orcid
    ids = author.get("ids") or {}
    return ids.get("orcid", "") or ""


def classify_role(author: dict[str, Any], works: list[dict[str, Any]]) -> str:
    """Heuristic classification: professor vs likely PhD student."""
    works_count = author.get("works_count") or 0
    cited_by_count = author.get("cited_by_count") or 0

    if works_count <= 8 and cited_by_count < 200:
        return "Likely PhD student / early-career researcher"

    if works_count <= 20 and cited_by_count < 800:
        recent_years = [
            w.get("publication_year")
            for w in works[:5]
            if w.get("publication_year")
        ]
        if recent_years and max(recent_years) >= 2022:
            return "Likely PhD student / postdoc"

    return "Professor / senior researcher"


def score_hs_friendliness(text: str) -> tuple[float, str, list[str]]:
    """Return score 0-1, label, and matched keywords from page/bio text."""
    if not text:
        return 0.2, "Unknown", []

    lowered = text.lower()
    matched_positive = [kw for kw in HS_POSITIVE_KEYWORDS if kw in lowered]
    matched_negative = [kw for kw in HS_NEGATIVE_KEYWORDS if kw in lowered]

    if matched_negative:
        return 0.05, "Unlikely (explicit restriction found)", matched_negative

    if len(matched_positive) >= 3:
        return 0.9, "High (strong outreach signals)", matched_positive
    if len(matched_positive) == 2:
        return 0.75, "Moderate-High", matched_positive
    if len(matched_positive) == 1:
        return 0.55, "Moderate", matched_positive

    if any(word in lowered for word in ["lab", "group", "students", "join us", "open positions"]):
        return 0.35, "Low-Moderate (no explicit HS signals)", []

    return 0.2, "Low (no outreach signals found)", []


def score_availability(author: dict[str, Any], works: list[dict[str, Any]]) -> float:
    """Estimate how active/reachable a researcher appears."""
    works_count = author.get("works_count") or 0
    recent_years = [w.get("publication_year") for w in works[:8] if w.get("publication_year")]

    score = 0.3
    if works_count >= 20:
        score += 0.15
    if works_count >= 50:
        score += 0.1

    if recent_years:
        latest = max(recent_years)
        if latest >= 2024:
            score += 0.25
        elif latest >= 2022:
            score += 0.15
        elif latest >= 2020:
            score += 0.05

    return min(score, 1.0)


def summarize_works(works: list[dict[str, Any]], limit: int = 5) -> list[dict[str, str]]:
    summaries = []
    for work in works[:limit]:
        title = work.get("title") or work.get("display_name") or "Untitled"
        year = work.get("publication_year")
        abstract = ""
        inverted = work.get("abstract_inverted_index")
        if inverted:
            words = [""] * (max(inverted.keys()) + 1 if inverted else 0)
            for word, positions in inverted.items():
                for pos in positions:
                    if pos < len(words):
                        words[pos] = word
            abstract = " ".join(words).strip()
        summaries.append(
            {
                "title": title,
                "year": str(year) if year else "n/a",
                "abstract": abstract[:500],
                "cited_by_count": str(work.get("cited_by_count") or 0),
            }
        )
    return summaries


def build_research_text(
    topics: list[dict[str, Any]],
    works: list[dict[str, Any]],
    extra_text: str = "",
) -> str:
    parts = []
    if topics:
        parts.append("Research topics: " + ", ".join(t["display_name"] for t in topics if t.get("display_name")))
    for work in works[:5]:
        title = work.get("title") or work.get("display_name")
        if title:
            parts.append(f"Paper: {title}")
        inverted = work.get("abstract_inverted_index")
        if inverted:
            words = [""] * (max(inverted.keys()) + 1)
            for word, positions in inverted.items():
                for pos in positions:
                    if pos < len(words):
                        words[pos] = word
            abstract = " ".join(words).strip()
            if abstract:
                parts.append(abstract[:400])
    if extra_text:
        parts.append(extra_text)
    return "\n".join(parts)


def enrich_author(
    author: dict[str, Any],
    client: OpenAlexClient,
    contact_text: str = "",
) -> dict[str, Any]:
    author_id = author.get("id", "")
    works = client.get_recent_works(author_id, per_page=10)
    topics = client.get_author_topics(author_id)

    role = classify_role(author, works)
    hs_score, hs_label, hs_keywords = score_hs_friendliness(contact_text)
    availability = score_availability(author, works)

    institution = _extract_institution(author)
    orcid = _extract_orcid(author)
    openalex_url = author.get("id", "")

    return {
        "id": _clean_id(author_id),
        "openalex_id": author_id,
        "name": author.get("display_name", "Unknown"),
        "institution": institution,
        "orcid": orcid,
        "openalex_url": openalex_url,
        "role": role,
        "works_count": author.get("works_count") or 0,
        "cited_by_count": author.get("cited_by_count") or 0,
        "interests": [t.get("display_name", "") for t in topics if t.get("display_name")],
        "recent_works": summarize_works(works),
        "research_text": build_research_text(topics, works, contact_text),
        "hs_friendliness_score": hs_score,
        "hs_friendliness_label": hs_label,
        "hs_keywords": hs_keywords,
        "availability_score": availability,
    }
