# Professor / PhD Outreach Finder

A local web app that helps you discover ML/AI professors and PhD students, rank them by fit with your resume, surface research interests and contact info, and generate personalized outreach emails.

## Features

- Discover researchers via the free [OpenAlex](https://openalex.org) API
- Upload your resume (PDF or DOCX) for semantic matching
- Rank candidates from highest to lowest chance of being a good fit
- Heuristic signal for high-school-student friendliness
- Show research interests, recent papers, and best-effort contact info
- Generate copy-ready personalized emails with [OpenRouter](https://openrouter.ai)

## Prerequisites

1. **Python 3.10+**
2. **Free OpenAlex API key** — get one at [openalex.org/settings/api](https://openalex.org/settings/api)
3. **OpenRouter API key** — get one at [openrouter.ai/keys](https://openrouter.ai/keys)

## Setup

```bash
cd professor-finder
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add your API keys (see below).

On first search, the app downloads `sentence-transformers/all-MiniLM-L6-v2` for semantic matching. If the model is unavailable, it falls back to keyword matching automatically.

## Configure your `.env` file

Open the file at `professor-finder/.env` in Cursor:

1. In the file explorer (left sidebar), open the `professor-finder` folder
2. Click `.env`
3. Replace the placeholder values:

```
OPENALEX_API_KEY=paste_your_openalex_key_here
OPENROUTER_API_KEY=paste_your_openrouter_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
```

You can also press `Cmd+P` (Mac) or `Ctrl+P` (Windows), type `.env`, and open it directly.

**Where to get keys:**
- OpenAlex (free): [openalex.org/settings/api](https://openalex.org/settings/api)
- OpenRouter: [openrouter.ai/keys](https://openrouter.ai/keys)

**Model options** (change `OPENROUTER_MODEL` in `.env`):
- `openai/gpt-4o-mini` — fast and affordable (default)
- `google/gemini-2.0-flash-001` — good quality, low cost
- `meta-llama/llama-3.1-8b-instruct:free` — free tier

## Run

```bash
streamlit run app.py
```

Open the URL shown in your terminal (usually `http://localhost:8501`).

## Usage

1. Enter research topics (defaults include machine learning, AI, NLP, etc.)
2. Optionally filter by institution name (e.g. "MIT", "Stanford")
3. Upload your resume
4. Click **Find and Rank Researchers**
5. Review ranked results, expand cards for details
6. Click **Generate Email** on any researcher and copy the template

## Limitations

- OpenAlex does not provide email addresses directly; the app tries to find public emails from ORCID/homepage pages
- "Takes high school students" and "PhD student" labels are heuristic guesses, not verified facts
- OpenRouter usage is billed per request (most models are very cheap)

## Project structure

```
app.py              # Streamlit UI
openalex_client.py  # OpenAlex API client
enrich.py           # Researcher enrichment and heuristics
contact.py          # Best-effort contact extraction
resume.py           # Resume parsing and profile extraction
matching.py         # Semantic matching and ranking
email_gen.py        # Personalized email generation
llm.py              # OpenRouter API client
config.py           # Configuration
```
