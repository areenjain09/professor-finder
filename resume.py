"""Resume parsing and LLM profile extraction via OpenRouter."""

from __future__ import annotations

import json
import re
from io import BytesIO
from typing import Any

from docx import Document
from pypdf import PdfReader

from llm import LLMError, call_llm

PROFILE_PROMPT = """You are helping a high school or early-career student find research mentors.

Read the resume below and return ONLY valid JSON with this schema:
{{
  "name": "student name if found else empty string",
  "education_level": "high school / undergraduate / other",
  "summary": "2-3 sentence summary of the student",
  "skills": ["skill1", "skill2"],
  "research_interests": ["interest1", "interest2"],
  "projects": ["short project description"],
  "experience_highlights": ["highlight1", "highlight2"],
  "keywords_for_matching": ["keyword1", "keyword2"]
}}

Resume:
{resume_text}
"""


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    parts = []
    for page in reader.pages:
        text = page.extract_text() or ""
        parts.append(text)
    return "\n".join(parts).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    document = Document(BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs).strip()


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    if lowered.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    if lowered.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")


def _fallback_profile(resume_text: str) -> dict[str, Any]:
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    snippet = " ".join(lines[:20])[:1200]
    words = re.findall(r"[A-Za-z]{4,}", resume_text.lower())
    freq: dict[str, int] = {}
    for word in words:
        freq[word] = freq.get(word, 0) + 1
    top_keywords = [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:12]]

    return {
        "name": "",
        "education_level": "high school",
        "summary": snippet[:400] or "Student interested in machine learning and AI research.",
        "skills": top_keywords[:8],
        "research_interests": ["machine learning", "artificial intelligence"],
        "projects": lines[:3],
        "experience_highlights": lines[3:6],
        "keywords_for_matching": top_keywords,
        "_source": "fallback",
    }


def _parse_json_response(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def build_profile_from_resume(resume_text: str, use_llm: bool = True) -> dict[str, Any]:
    if not resume_text.strip():
        raise ValueError("Resume appears empty.")

    if not use_llm:
        return _fallback_profile(resume_text)

    try:
        raw = call_llm(PROFILE_PROMPT.format(resume_text=resume_text[:8000]))
        parsed = _parse_json_response(raw)
        if parsed:
            parsed["_source"] = "openrouter"
            return parsed
    except (LLMError, Exception):
        pass

    profile = _fallback_profile(resume_text)
    profile["_note"] = "OpenRouter unavailable; used keyword fallback parser."
    return profile


def profile_to_matching_text(profile: dict[str, Any]) -> str:
    parts = [
        profile.get("summary", ""),
        "Skills: " + ", ".join(profile.get("skills", [])),
        "Research interests: " + ", ".join(profile.get("research_interests", [])),
        "Projects: " + "; ".join(profile.get("projects", [])),
        "Highlights: " + "; ".join(profile.get("experience_highlights", [])),
        "Keywords: " + ", ".join(profile.get("keywords_for_matching", [])),
    ]
    return "\n".join(p for p in parts if p)
