"""Semantic matching and ranking of researchers against a resume profile."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from config import EMBEDDING_MODEL

_model = None
_model_load_failed = False


def get_embedding_model():
    global _model, _model_load_failed
    if _model_load_failed:
        return None
    if _model is None:
        try:
            import os

            from sentence_transformers import SentenceTransformer

            try:
                _model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
            except Exception:
                if os.getenv("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
                    raise
                _model = SentenceTransformer(EMBEDDING_MODEL)
        except Exception:
            _model_load_failed = True
            return None
    return _model


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _keyword_fit_score(resume_text: str, research_text: str) -> float:
    resume_tokens = _tokenize(resume_text)
    research_tokens = _tokenize(research_text)
    if not resume_tokens or not research_tokens:
        return 0.0
    overlap = len(resume_tokens & research_tokens)
    union = len(resume_tokens | research_tokens)
    return overlap / union if union else 0.0


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_fit_score(resume_text: str, research_text: str) -> float:
    if not resume_text.strip() or not research_text.strip():
        return 0.0

    model = get_embedding_model()
    if model is None:
        return max(0.0, min(1.0, _keyword_fit_score(resume_text, research_text)))

    embeddings = model.encode([resume_text, research_text], normalize_embeddings=True)
    return max(0.0, min(1.0, _cosine_similarity(embeddings[0], embeddings[1])))


def compute_final_score(
    fit_score: float,
    hs_score: float,
    availability_score: float,
    weights: dict[str, float] | None = None,
) -> float:
    weights = weights or {
        "fit": 0.55,
        "hs": 0.30,
        "availability": 0.15,
    }
    final = (
        fit_score * weights["fit"]
        + hs_score * weights["hs"]
        + availability_score * weights["availability"]
    )
    return round(max(0.0, min(1.0, final)) * 100, 1)


def chance_label(score: float) -> str:
    if score >= 80:
        return "Very High"
    if score >= 65:
        return "High"
    if score >= 50:
        return "Moderate"
    if score >= 35:
        return "Low"
    return "Very Low"


def rank_researchers(
    researchers: list[dict[str, Any]],
    resume_text: str,
    min_hs_score: float = 0.0,
) -> list[dict[str, Any]]:
    ranked = []
    for researcher in researchers:
        hs_score = researcher.get("hs_friendliness_score", 0.2)
        if hs_score < min_hs_score:
            continue

        fit_score = compute_fit_score(resume_text, researcher.get("research_text", ""))
        availability = researcher.get("availability_score", 0.3)
        final_score = compute_final_score(fit_score, hs_score, availability)

        enriched = dict(researcher)
        enriched["fit_score"] = round(fit_score * 100, 1)
        enriched["final_score"] = final_score
        enriched["chance_label"] = chance_label(final_score)
        ranked.append(enriched)

    ranked.sort(key=lambda r: r["final_score"], reverse=True)
    for idx, researcher in enumerate(ranked, start=1):
        researcher["rank"] = idx
    return ranked
