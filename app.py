"""Streamlit UI for Professor / PhD Outreach Finder."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from config import DEFAULT_ML_TOPICS, OPENALEX_API_KEY, OPENROUTER_API_KEY, OPENROUTER_MODEL
from contact import find_contact_info
from email_gen import generate_email
from enrich import enrich_author
from matching import rank_researchers
from openalex_client import OpenAlexClient
from resume import build_profile_from_resume, extract_resume_text, profile_to_matching_text


st.set_page_config(
    page_title="Professor / PhD Outreach Finder",
    page_icon="🎓",
    layout="wide",
)

st.title("Professor / PhD Outreach Finder")
st.caption(
    "Discover ML/AI researchers, rank them against your resume, and generate personalized outreach emails."
)


def _init_state():
    defaults = {
        "researchers": [],
        "student_profile": None,
        "resume_text": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


with st.sidebar:
    st.header("Search settings")

    if not OPENALEX_API_KEY:
        st.warning("Add your OpenAlex API key to `.env` (see README).")
    if not OPENROUTER_API_KEY:
        st.warning("Add your OpenRouter API key to `.env` for resume parsing and emails.")

    topic_input = st.text_area(
        "Research topics (one per line)",
        value="\n".join(DEFAULT_ML_TOPICS),
        height=140,
    )
    institution_query = st.text_input(
        "Institution filter (optional)",
        placeholder="e.g. Stanford, MIT, Berkeley",
    )
    max_results = st.slider("Max researchers", min_value=10, max_value=100, value=30, step=5)
    min_hs_filter = st.select_slider(
        "Minimum high-school friendliness",
        options=[0.0, 0.2, 0.35, 0.55, 0.75],
        value=0.0,
        format_func=lambda x: {
            0.0: "Show all",
            0.2: "Low+",
            0.35: "Low-Moderate+",
            0.55: "Moderate+",
            0.75: "Moderate-High+",
        }[x],
    )
    include_contact_lookup = st.checkbox("Try to find public emails (slower)", value=True)
    use_llm = st.checkbox("Use OpenRouter for resume/email (recommended)", value=True)
    st.caption(f"OpenRouter model: `{OPENROUTER_MODEL}`")

    uploaded_resume = st.file_uploader(
        "Upload resume (PDF, DOCX, or TXT)",
        type=["pdf", "docx", "txt"],
    )

    run_search = st.button("Find and Rank Researchers", type="primary", use_container_width=True)


def resolve_topic_ids(client: OpenAlexClient, queries: list[str]) -> list[dict[str, Any]]:
    topics: list[dict[str, Any]] = []
    seen: set[str] = set()
    for query in queries:
        query = query.strip()
        if not query:
            continue
        for topic in client.resolve_topics(query, per_page=2):
            topic_id = topic.get("id", "")
            short_id = topic_id.split("/")[-1] if topic_id else ""
            if short_id and short_id not in seen:
                seen.add(short_id)
                topics.append(
                    {
                        "id": short_id,
                        "display_name": topic.get("display_name", query),
                        "works_count": topic.get("works_count", 0),
                    }
                )
    return topics


def discover_and_rank(
    topic_queries: list[str],
    institution_query: str,
    resume_bytes: bytes | None,
    resume_name: str,
    max_results: int,
    min_hs_filter: float,
    include_contact_lookup: bool,
    use_llm: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str]:
    if not OPENALEX_API_KEY:
        raise ValueError("OpenAlex API key is missing. Add OPENALEX_API_KEY to your .env file.")

    if not resume_bytes:
        raise ValueError("Please upload your resume before searching.")

    client = OpenAlexClient()
    topics = resolve_topic_ids(client, topic_queries)
    if not topics:
        raise ValueError("Could not resolve any research topics. Try different topic names.")

    institution_id = None
    institution_name = ""
    if institution_query.strip():
        institution = client.resolve_institution(institution_query.strip())
        if institution:
            institution_id = institution.get("id", "").split("/")[-1]
            institution_name = institution.get("display_name", institution_query)

    topic_ids = [t["id"] for t in topics]
    per_page = min(25, max_results)
    max_pages = max(1, (max_results + per_page - 1) // per_page)

    authors = client.find_authors_by_topics(
        topic_ids=topic_ids,
        institution_id=institution_id,
        per_page=per_page,
        max_pages=max_pages,
    )
    authors = authors[:max_results]

    resume_text = extract_resume_text(resume_name, resume_bytes)
    student_profile = build_profile_from_resume(resume_text, use_llm=use_llm)
    resume_match_text = profile_to_matching_text(student_profile)

    enriched_list: list[dict[str, Any]] = []
    progress = st.progress(0.0, text="Enriching researchers...")
    total = max(len(authors), 1)

    for idx, author in enumerate(authors):
        contact_info = {"contact_text": "", "emails": [], "primary_email": "", "homepages": []}
        if include_contact_lookup:
            orcid = ""
            ids = author.get("ids") or {}
            orcid = author.get("orcid") or ids.get("orcid", "") or ""
            institution = ""
            if author.get("last_known_institutions"):
                institution = author["last_known_institutions"][0].get("display_name", "")
            contact_info = find_contact_info(
                name=author.get("display_name", ""),
                institution=institution,
                orcid=orcid,
            )

        enriched = enrich_author(
            author,
            client,
            contact_text=contact_info.get("contact_text", ""),
        )
        enriched["contact"] = contact_info
        enriched["resolved_topics"] = [t["display_name"] for t in topics]
        if institution_name:
            enriched["filter_institution"] = institution_name
        enriched_list.append(enriched)
        progress.progress((idx + 1) / total, text=f"Enriched {idx + 1}/{total} researchers")

    progress.empty()
    ranked = rank_researchers(enriched_list, resume_match_text, min_hs_score=min_hs_filter)
    return ranked, student_profile, resume_text


if run_search:
    try:
        with st.spinner("Searching OpenAlex and ranking matches..."):
            ranked, profile, resume_text = discover_and_rank(
                topic_queries=topic_input.splitlines(),
                institution_query=institution_query,
                resume_bytes=uploaded_resume.getvalue() if uploaded_resume else None,
                resume_name=uploaded_resume.name if uploaded_resume else "",
                max_results=max_results,
                min_hs_filter=min_hs_filter,
                include_contact_lookup=include_contact_lookup,
                use_llm=use_llm,
            )
        st.session_state["researchers"] = ranked
        st.session_state["student_profile"] = profile
        st.session_state["resume_text"] = resume_text
        st.success(f"Found and ranked {len(ranked)} researchers.")
    except Exception as exc:
        st.error(str(exc))


if st.session_state["student_profile"]:
    with st.expander("Your parsed resume profile", expanded=False):
        st.json(st.session_state["student_profile"])


researchers = st.session_state["researchers"]
if researchers:
    table_rows = []
    for r in researchers:
        contact = r.get("contact", {})
        table_rows.append(
            {
                "Rank": r.get("rank"),
                "Chance": r.get("chance_label"),
                "Score": r.get("final_score"),
                "Fit": r.get("fit_score"),
                "HS Friendly": r.get("hs_friendliness_label"),
                "Name": r.get("name"),
                "Role": r.get("role"),
                "Institution": r.get("institution"),
                "Email": contact.get("primary_email") or "Not found",
            }
        )

    st.subheader("Ranked researchers")
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.subheader("Researcher details")
    for researcher in researchers:
        contact = researcher.get("contact", {})
        header = (
            f"#{researcher.get('rank')} — {researcher.get('name')} "
            f"({researcher.get('chance_label')}, score {researcher.get('final_score')})"
        )
        with st.expander(header, expanded=researcher.get("rank", 99) <= 3):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Institution:** {researcher.get('institution') or 'Unknown'}")
                st.markdown(f"**Role:** {researcher.get('role')}")
                st.markdown(f"**Works / Citations:** {researcher.get('works_count')} / {researcher.get('cited_by_count')}")
                st.markdown(f"**HS friendliness:** {researcher.get('hs_friendliness_label')} ({researcher.get('hs_friendliness_score')})")
                if researcher.get("hs_keywords"):
                    st.markdown("**Matched HS signals:** " + ", ".join(researcher["hs_keywords"]))
                st.markdown(f"**Fit score:** {researcher.get('fit_score')}")
                st.markdown(f"**OpenAlex:** {researcher.get('openalex_url')}")
                if researcher.get("orcid"):
                    st.markdown(f"**ORCID:** {researcher['orcid']}")

            with col2:
                st.markdown("**Contact**")
                if contact.get("primary_email"):
                    st.code(contact["primary_email"])
                else:
                    st.info("No public email found automatically.")
                if contact.get("homepages"):
                    for url in contact["homepages"][:3]:
                        st.markdown(f"- [Homepage/Lab]({url})")
                if contact.get("google_scholar_search"):
                    st.markdown(f"- [Google Scholar search]({contact['google_scholar_search']})")

            interests = researcher.get("interests") or []
            if interests:
                st.markdown("**Research interests:** " + ", ".join(interests))

            works = researcher.get("recent_works") or []
            if works:
                st.markdown("**Recent research**")
                for work in works:
                    st.markdown(
                        f"- *{work.get('title')}* ({work.get('year')}) — "
                        f"{work.get('cited_by_count')} citations"
                    )
                    if work.get("abstract"):
                        st.caption(work["abstract"][:300] + ("..." if len(work["abstract"]) > 300 else ""))

            email_key = f"email_{researcher.get('id')}"
            if st.button("Generate personalized email", key=f"gen_{researcher.get('id')}"):
                with st.spinner("Generating email..."):
                    email_text = generate_email(
                        st.session_state["student_profile"],
                        researcher,
                        use_llm=use_llm,
                    )
                st.session_state[email_key] = email_text

            if email_key in st.session_state:
                st.text_area(
                    "Email template (edit and copy)",
                    value=st.session_state[email_key],
                    height=280,
                    key=f"textarea_{researcher.get('id')}",
                )
                st.code(st.session_state[email_key], language=None)
                st.download_button(
                    label="Download email as .txt",
                    data=st.session_state[email_key],
                    file_name=f"email_{researcher.get('name', 'researcher').replace(' ', '_')}.txt",
                    mime="text/plain",
                    key=f"download_{researcher.get('id')}",
                )

    st.download_button(
        label="Download all results as JSON",
        data=json.dumps(researchers, indent=2, default=str),
        file_name="ranked_researchers.json",
        mime="application/json",
    )
else:
    st.info(
        "Upload your resume, adjust topics if needed, then click **Find and Rank Researchers** in the sidebar."
    )
