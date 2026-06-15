"""OpenAlex API client for discovering researchers and their works."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlencode

import requests

from config import OPENALEX_API_KEY, OPENALEX_BASE_URL, REQUEST_TIMEOUT


class OpenAlexClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or OPENALEX_API_KEY
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "ProfessorFinder/1.0"})
        self._last_request_at = 0.0
        self._min_interval = 0.15

    def _params(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self.api_key:
            params["api_key"] = self.api_key
        if extra:
            params.update(extra)
        return params

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        elapsed = time.time() - self._last_request_at
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)

        url = f"{OPENALEX_BASE_URL}{path}"
        response = self.session.get(
            url,
            params=self._params(params),
            timeout=REQUEST_TIMEOUT,
        )
        self._last_request_at = time.time()
        response.raise_for_status()
        return response.json()

    def resolve_topics(self, query: str, per_page: int = 5) -> list[dict[str, Any]]:
        data = self._get(
            "/topics",
            {"search": query, "per_page": per_page, "sort": "works_count:desc"},
        )
        return data.get("results", [])

    def resolve_institution(self, query: str) -> dict[str, Any] | None:
        data = self._get(
            "/institutions",
            {"search": query, "per_page": 1, "sort": "works_count:desc"},
        )
        results = data.get("results", [])
        return results[0] if results else None

    def find_authors_by_topics(
        self,
        topic_ids: list[str],
        institution_id: str | None = None,
        per_page: int = 25,
        max_pages: int = 4,
    ) -> list[dict[str, Any]]:
        """Discover authors publishing in the given topics."""
        topic_filter = "|".join(f"topics.id:{tid}" for tid in topic_ids)
        filters = [topic_filter]
        if institution_id:
            filters.append(f"last_known_institutions.id:{institution_id}")

        all_authors: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for page in range(1, max_pages + 1):
            data = self._get(
                "/authors",
                {
                    "filter": ",".join(filters),
                    "per_page": per_page,
                    "page": page,
                    "sort": "works_count:desc",
                },
            )
            results = data.get("results", [])
            if not results:
                break

            for author in results:
                author_id = author.get("id", "")
                if author_id and author_id not in seen_ids:
                    seen_ids.add(author_id)
                    all_authors.append(author)

            if len(results) < per_page:
                break

        if all_authors:
            return all_authors

        return self._find_authors_via_works(topic_ids, institution_id, per_page, max_pages)

    def _find_authors_via_works(
        self,
        topic_ids: list[str],
        institution_id: str | None,
        per_page: int,
        max_pages: int,
    ) -> list[dict[str, Any]]:
        """Fallback: discover authors from recent works in topic."""
        topic_filter = "|".join(f"topics.id:{tid}" for tid in topic_ids)
        filters = [topic_filter, "publication_year:>2018"]
        if institution_id:
            filters.append(f"authorships.institutions.id:{institution_id}")

        author_ids: list[str] = []
        seen: set[str] = set()

        for page in range(1, max_pages + 1):
            data = self._get(
                "/works",
                {
                    "filter": ",".join(filters),
                    "per_page": per_page,
                    "page": page,
                    "sort": "cited_by_count:desc",
                },
            )
            for work in data.get("results", []):
                for authorship in work.get("authorships", []):
                    author = authorship.get("author") or {}
                    author_id = author.get("id")
                    if author_id and author_id not in seen:
                        seen.add(author_id)
                        author_ids.append(author_id)

            if len(data.get("results", [])) < per_page:
                break

        authors: list[dict[str, Any]] = []
        for author_id in author_ids[: per_page * max_pages]:
            try:
                author = self.get_author(author_id)
                authors.append(author)
            except requests.RequestException:
                continue
        return authors

    def get_author(self, author_id: str) -> dict[str, Any]:
        short_id = author_id.split("/")[-1] if "/" in author_id else author_id
        return self._get(f"/authors/{short_id}")

    def get_recent_works(
        self,
        author_id: str,
        per_page: int = 10,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        short_id = author_id.split("/")[-1] if "/" in author_id else author_id
        works: list[dict[str, Any]] = []

        for page in range(1, max_pages + 1):
            data = self._get(
                "/works",
                {
                    "filter": f"authorships.author.id:{short_id}",
                    "per_page": per_page,
                    "page": page,
                    "sort": "publication_year:desc",
                },
            )
            batch = data.get("results", [])
            works.extend(batch)
            if len(batch) < per_page:
                break

        return works

    def get_author_topics(self, author_id: str, limit: int = 8) -> list[dict[str, Any]]:
        """Aggregate top topics from an author's recent works."""
        works = self.get_recent_works(author_id, per_page=25, max_pages=2)
        topic_counts: dict[str, dict[str, Any]] = {}

        for work in works:
            for topic in work.get("topics", []):
                topic_id = topic.get("id", "")
                if not topic_id:
                    continue
                if topic_id not in topic_counts:
                    topic_counts[topic_id] = {
                        "id": topic_id,
                        "display_name": topic.get("display_name", ""),
                        "count": 0,
                    }
                topic_counts[topic_id]["count"] += 1

        ranked = sorted(topic_counts.values(), key=lambda t: t["count"], reverse=True)
        return ranked[:limit]
