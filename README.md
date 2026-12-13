# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, and the **Adzuna Jobs API** that turns a hiring request into an evidence-backed talent market brief in both **JSON** and **Markdown**.

---

## What It Does

1. **Structured Intake & Ambiguity Detection (`intake`):**
   Parses natural-language hiring requests into a typed `AgentState` (`role`, `location`, `country_code`, `seniority`, `work_mode`, `currency`). Evaluates whether all four core dimensions are present before searching.
2. **Human-in-the-Loop Pause #1 — Clarification (`clarify`):**
   When key details are missing (e.g., `"Engineer, Texas"` or `"Data Analyst in Bangalore"` without seniority/work mode), the graph freezes via LangGraph `interrupt()` backed by `MemorySaver`, asks 1–3 targeted questions, and resumes on the exact same `thread_id` via `Command(resume=...)`. Leaving optional fields (seniority or work mode) blank defaults to searching across all levels and logs that assumption in the run notes.
3. **Search Plan Approval Pause #2 (`approve_plan`):**
   Generates 2–3 clean job title variants and pauses via `interrupt()` so a recruiter can inspect or edit the queries, target city, and lookback window (`30`, `60`, or `90` days) before external API calls fire.
4. **Tool-Calling Job Collection & Bounded Retry Loop (`fetch_jobs` ↔ `broaden_search`):**
   Exposes the Adzuna API as a LangChain `@tool` (`search_adzuna_jobs`) bound to the LLM. If fewer than 15 postings are collected, a conditional edge routes through `broaden_search` up to **2 times** (widening titles and date windows) before proceeding with a low-volume caveat.
5. **Hybrid Map-Reduce Market Analysis (`prepare_analysis` → `Send` → `aggregate_analysis`):**
   - **Deterministic Python Analytics:** Deduplicates postings by Adzuna ID and `(title, company, location)`, calculates recency (`7d` / `30d`) and top hiring employers, normalizes hourly/monthly pay to annual figures, and computes exact compensation statistics (min, 25th percentile, median, 75th percentile, max, and disclosure rate).
   - **Parallel Skill Extraction (`LangGraph Send` API):** Splits unique postings into chunks of 40 (safely scaling past 200+ postings) and dispatches concurrent `extract_skill_batch` workers via `Send()`. Each worker normalizes spelling variants (e.g., `Postgres` → `PostgreSQL`, `AI` → `Artificial Intelligence`) and deduplicates skills per posting before merging results.
6. **Cross-Run Long-Term Memory (`LangGraph Store`):**
   Uses `InMemoryStore` keyed by `("users", user_id)` to remember a recruiter's preferred reporting currency (converting local market salaries when needed) and preferred lookback window across separate runs (`thread_id`s).
7. **Pydantic-Validated Market Brief (`generate_brief`):**
   Produces a strict `MarketBrief` schema rendered into both structured JSON and client-ready Markdown, complete with insight-level confidence tags (`High`, `Medium`, `Low`), a hiring outlook (`Favourable`, `Competitive`, `Hard to fill`), and full run notes.

---

## Project Structure

```text
talent-market-scout/
├── app/
│   ├── config.py                  # Multi-model LLM setup, fallbacks & exponential backoff
│   ├── graph/
│   │   ├── state.py               # TypedDict AgentState (with reducer) & BatchWorkerState
│   │   ├── nodes.py               # Graph nodes, Store integration, Send workers & HITL interrupts
│   │   └── workflow.py            # StateGraph wiring, conditional edges & parallel Send fan-out
│   ├── schemas/
│   │   └── brief.py               # Pydantic MarketBrief output models & Markdown renderer
│   ├── services/
│   │   ├── deduplicator.py        # Exact ID + signature posting deduplication
│   │   ├── salary_analyzer.py     # Period/currency normalization & median/IQR statistics
│   │   └── skill_extractor.py     # Map-reduce canonical skill extraction & alias merging
│   └── tools/
│       └── adzuna_tool.py         # @tool wrapper around live Adzuna Jobs API with retries
├── samples/                       # Sample JSON & Markdown runs (clear & ambiguous requests)
├── cli_runner.py                  # Interactive CLI runner & sample generator
├── ui_app.py                      # Streamlit web UI with live status & HITL forms
├── .env.example                   # Environment variable template
├── requirements.txt
└── README.md


Setup & Installation
1. Clone the Repository & Create a Virtual Environment
Bash
git clone <your-public-repo-url>
cd talent-market-scout

python -m venv .venv
# Activate virtual environment:
# Mac/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
2. Install Dependencies
Bash
pip install -r requirements.txt
3. Configure API Keys
Copy .env.example to .env and add your credentials:

Bash
cp .env.example .env
Required keys in .env:

LLM Provider: GOOGLE_API_KEY (default, uses gemini-4-hydrogen with gemini-3.5-flash-lite fallback) or OPENAI_API_KEY (gpt-4o-mini).

Adzuna Jobs API: ADZUNA_APP_ID and ADZUNA_APP_KEY from developer.adzuna.com.

How to Run
Option A: Streamlit Web UI (Recommended for Interactive Demos)
Bash
streamlit run ui_app.py
Enter a hiring request (e.g., Mid-level Data Analyst in Bangalore, Hybrid or Engineer, Texas).

Use the sidebar to test cross-run LangGraph Store preferences (Recruiter / User ID and Preferred Currency Override).

Respond to clarification or search-plan approval prompts when paused, then download the final .md or .json brief.

Option B: CLI Runner (Reproduces samples/ Outputs)
Bash
python cli_runner.py
Runs both a clear request (Mid-level Data Analyst in Bangalore, Hybrid) and an ambiguous request (Engineer, Texas), saving their transcripts, questions/answers, and final JSON + Markdown briefs into samples/.

Confidence Tag Thresholds
Every insight in the generated brief carries an explicit confidence tag tied to its underlying sample size:

High: 30 or more relevant postings with direct (non-predicted) observations.

Medium: 15–29 observations, or 30+ postings where compensation relies on Adzuna-predicted salary estimates.

Low: Fewer than 15 observations (e.g., low salary disclosure markets or niche roles after max retries).

Known Limitations
Truncated Job Descriptions (~500 Characters): Adzuna's search endpoint returns description excerpts rather than full job posts, meaning skills listed further down in a job ad are undercounted.

Salary Disclosure Sparsity & Predicted Estimates: Markets such as India have low salary disclosure (~10% of listings), making pay bands directional (Low confidence). Conversely, US Adzuna listings often include algorithmic salary estimates (salary_is_predicted="1"), which are tracked and disclosed in run notes so users know when benchmarks rely on modeled estimates.

Keyword Title Matching Noise: Adzuna's what parameter performs keyword matching rather than strict seniority classification, so queries like "Junior Software Engineer" can occasionally pull senior postings that mention mentoring junior engineers.

In-Memory Checkpointing & Store: Both MemorySaver and InMemoryStore persist data in process RAM for local demonstration; restarting the Python process clears active paused threads and stored preferences (a production deployment would swap in PostgresSaver / PostgresStore).

Static Reference FX Rates: Cross-currency reporting (e.g., viewing Indian or UK salaries in USD via Store preferences) uses static reference conversion rates rather than live daily FX feeds.