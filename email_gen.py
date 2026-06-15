"""Personalized outreach email generation via OpenRouter."""

from __future__ import annotations

from typing import Any

from llm import call_llm

EMAIL_PROMPT = """Write a concise, professional outreach email from a student to a researcher.

Requirements:
- 150-220 words
- Mention one specific recent paper by name
- Connect the student's background to the professor's research
- Politely ask about research opportunities for a high school student
- Warm but not overly casual
- Do not invent facts not present in the student profile
- Include subject line on first line as: Subject: ...
- End with placeholders [Your Name] and [Your School] if student name is missing

Student profile:
{student_profile}

Researcher:
Name: {researcher_name}
Institution: {institution}
Role: {role}
Interests: {interests}
Recent paper: {recent_paper}

Return only the email text.
"""


def _format_student_profile(profile: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"Name: {profile.get('name') or '[Your Name]'}",
            f"Education: {profile.get('education_level', 'high school')}",
            f"Summary: {profile.get('summary', '')}",
            f"Skills: {', '.join(profile.get('skills', []))}",
            f"Research interests: {', '.join(profile.get('research_interests', []))}",
            f"Projects: {'; '.join(profile.get('projects', []))}",
            f"Highlights: {'; '.join(profile.get('experience_highlights', []))}",
        ]
    )


def _pick_recent_paper(researcher: dict[str, Any]) -> str:
    works = researcher.get("recent_works") or []
    if not works:
        return "their recent work in machine learning and AI"
    paper = works[0]
    title = paper.get("title", "a recent publication")
    year = paper.get("year", "")
    abstract = paper.get("abstract", "")
    return f'"{title}" ({year}). {abstract[:250]}'.strip()


def generate_email(
    student_profile: dict[str, Any],
    researcher: dict[str, Any],
    use_llm: bool = True,
) -> str:
    interests = ", ".join(researcher.get("interests", [])[:6]) or "machine learning and AI"
    recent_paper = _pick_recent_paper(researcher)

    if not use_llm:
        return _fallback_email(student_profile, researcher, recent_paper)

    prompt = EMAIL_PROMPT.format(
        student_profile=_format_student_profile(student_profile),
        researcher_name=researcher.get("name", "Professor"),
        institution=researcher.get("institution", ""),
        role=researcher.get("role", "researcher"),
        interests=interests,
        recent_paper=recent_paper,
    )

    try:
        return call_llm(prompt).strip()
    except Exception:
        return _fallback_email(student_profile, researcher, recent_paper)


def _fallback_email(
    student_profile: dict[str, Any],
    researcher: dict[str, Any],
    recent_paper: str,
) -> str:
    name = student_profile.get("name") or "[Your Name]"
    school = "[Your School]"
    summary = student_profile.get("summary", "I am passionate about machine learning and AI research.")
    interests = ", ".join(student_profile.get("research_interests", [])[:4]) or "machine learning"
    researcher_name = researcher.get("name", "Professor")
    institution = researcher.get("institution", "your institution")

    return f"""Subject: Research opportunity inquiry — {interests}

Dear {researcher_name},

My name is {name}, and I am a high school student at {school}. {summary}

I recently read about your work, including {recent_paper}, and was especially interested in how it connects to my background in {interests}. I would love to learn whether you might have opportunities for a motivated high school student to contribute to your group, even in a remote or introductory capacity.

I have experience with {', '.join(student_profile.get('skills', [])[:5]) or 'programming and independent projects'}, and I am eager to learn more about research in your lab at {institution}.

Thank you for your time. I would appreciate any guidance on whether you mentor high school students or could suggest a good next step.

Sincerely,
{name}
{school}
"""
