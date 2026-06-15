"""Lightweight smoke tests for Professor Finder modules."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def test_imports():
    import contact  # noqa: F401
    import email_gen  # noqa: F401
    import enrich  # noqa: F401
    import matching  # noqa: F401
    import openalex_client  # noqa: F401
    import resume  # noqa: F401
    print("imports_ok")


def test_resume_fallback():
    from resume import build_profile_from_resume, profile_to_matching_text

    text = (ROOT / "sample_resume.txt").read_text()
    profile = build_profile_from_resume(text, use_llm=False)
    assert profile.get("skills"), "expected skills from fallback parser"
    match_text = profile_to_matching_text(profile)
    assert "machine learning" in match_text.lower() or "python" in match_text.lower()
    print("resume_fallback_ok")


def test_hs_scoring():
    from enrich import score_hs_friendliness

    score, label, keywords = score_hs_friendliness(
        "Our lab welcomes high school students through summer research and outreach mentoring."
    )
    assert score >= 0.55, f"expected moderate+ score, got {score}"
    print("hs_scoring_ok", score, label, keywords)


def test_email_fallback():
    from email_gen import generate_email

    profile = {
        "name": "Alex Student",
        "education_level": "high school",
        "summary": "Interested in ML research.",
        "skills": ["Python", "PyTorch"],
        "research_interests": ["machine learning"],
        "projects": ["sentiment analysis"],
        "experience_highlights": ["science fair"],
    }
    researcher = {
        "name": "Dr. Example",
        "institution": "Example University",
        "role": "Professor",
        "interests": ["machine learning", "NLP"],
        "recent_works": [{"title": "A Great Paper", "year": "2024", "abstract": "About transformers."}],
    }
    email = generate_email(profile, researcher, use_llm=False)
    assert "Dr. Example" in email
    assert "A Great Paper" in email
    print("email_fallback_ok")


def test_matching():
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    from matching import compute_final_score, rank_researchers

    researchers = [
        {
            "name": "A",
            "research_text": "machine learning natural language processing transformers",
            "hs_friendliness_score": 0.8,
            "availability_score": 0.7,
        },
        {
            "name": "B",
            "research_text": "quantum chemistry unrelated field",
            "hs_friendliness_score": 0.2,
            "availability_score": 0.4,
        },
    ]
    ranked = rank_researchers(
        researchers,
        "machine learning NLP python pytorch student projects",
        min_hs_score=0.0,
    )
    assert ranked[0]["name"] == "A"
    assert compute_final_score(0.9, 0.8, 0.7) > 0
    print("matching_ok", ranked[0]["final_score"])


if __name__ == "__main__":
    test_imports()
    test_resume_fallback()
    test_hs_scoring()
    test_email_fallback()
    test_matching()
    print("all_tests_passed")
