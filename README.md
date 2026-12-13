# Talent Market Scout Agent

**Live Demo:** [Try Talent Market Scout Agent](https://talent-market-scout-m5u9psxgbvcnwrxzzl9fnd.streamlit.app/)


An evidence-backed talent-market research agent that turns a natural-language hiring request into a structured market brief. It uses **LangGraph** to coordinate the workflow, **LangChain** for tool integration, and the **Adzuna Jobs API** to collect live job-posting data.

The agent keeps a recruiter in control at key decision points: it asks for missing hiring details, presents a search plan for approval, and only then starts the external job search. The final report is validated with Pydantic and delivered in both **JSON** and **Markdown** formats.

---

## Table of Contents

- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Analysis Methodology](#analysis-methodology)
- [Output](#output)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Configuration](#configuration)
- [Run the Agent](#run-the-agent)
- [Confidence Levels](#confidence-levels)
- [Known Limitations](#known-limitations)

---

## Key Features

### 1. Structured request intake

The `intake` node converts a natural-language hiring request into a typed `AgentState` containing:

- `role`
- `location`
- `country_code`
- `seniority`
- `work_mode`
- `currency`

It checks whether the four core search dimensions—**role, location, seniority, and work mode**—are sufficiently clear before moving to job discovery.

### 2. Human-in-the-loop clarification

When important details are missing or ambiguous, the graph pauses at the `clarify` node using LangGraph's `interrupt()` mechanism.

- The agent asks one to three targeted questions.
- The recruiter supplies the missing information.
- The graph resumes from the paused point using the same `thread_id` and `Command(resume=...)`.
- Optional seniority or work-mode fields can be left blank. In that case, the agent searches across all levels or modes and records the assumption in the run notes.

For example, a request such as `Engineer, Texas` may need additional details before a useful search can be prepared.

### 3. Search-plan approval

Before calling the external jobs API, the `approve_plan` node presents a proposed search plan for review. The recruiter can inspect or edit:

- Two or three job-title search variants
- Target city or location
- Lookback window: 30, 60, or 90 days

The graph pauses again until the recruiter approves the plan.

### 4. Adzuna tool integration and bounded retries

The `search_adzuna_jobs` function is exposed as a LangChain `@tool` and bound to the LLM for job retrieval through the Adzuna Jobs API.

If fewer than **15 postings** are collected, the workflow can route through `broaden_search` and retry with broader title variants and a wider date window. It allows up to **two broadening attempts** before continuing with a low-volume caveat.

### 5. Hybrid map-reduce analysis

The analysis combines deterministic Python calculations with parallel LLM-assisted skill extraction.

- **Deterministic analysis:** deduplicates postings, calculates recency and employer counts, normalizes salary periods, and computes compensation statistics.
- **Parallel skill extraction:** divides unique postings into batches of 40 and dispatches workers using LangGraph's `Send()` API.
- **Aggregation:** merges the worker results, canonicalizes skill names, and prepares the combined market analysis.

This design supports larger result sets, including searches with more than 200 postings.

### 6. Cross-run recruiter preferences

LangGraph's `InMemoryStore` saves recruiter preferences under `("users", user_id)`, independently of an individual graph `thread_id`.

The store remembers:

- Preferred reporting currency
- Preferred lookback window

When a recruiter requests a different reporting currency, the agent converts local salary figures using the configured static reference FX rates.

### 7. Validated market brief

The `generate_brief` node creates a Pydantic-validated `MarketBrief`. The report includes:

- Market insights with confidence labels
- Hiring outlook: `Favourable`, `Competitive`, or `Hard to fill`
- Compensation and skill analysis
- Run notes, including relevant assumptions and data caveats
- JSON and Markdown renderings

---

## How It Works

The workflow is organized as a LangGraph state machine. Human approval gates prevent the agent from searching with incomplete requirements or an unreviewed search plan.

```mermaid
flowchart TD
    A[Recruiter submits hiring request] --> B[intake]
    B --> C{Core details complete?}
    C -- No --> D[clarify: interrupt and ask questions]
    D --> E[Resume with same thread_id]
    E --> B
    C -- Yes --> F[Build search plan]
    F --> G[approve_plan: recruiter reviews plan]
    G --> H[Resume after approval]
    H --> I[fetch_jobs: call Adzuna tool]
    I --> J{At least 15 postings?}
    J -- No, attempts remain --> K[broaden_search]
    K --> I
    J -- Yes or retry limit reached --> L[prepare_analysis]
    L --> M[Deterministic Python analytics]
    L --> N[Send: parallel skill-extraction workers]
    M --> O[aggregate_analysis]
    N --> O
    O --> P[generate_brief]
    P --> Q[JSON + Markdown market brief]
```

### Important LangGraph concepts used

| Concept | How it is used in this project |
|---|---|
| `StateGraph` | Defines the agent workflow and connects its nodes. |
| `AgentState` | Carries the hiring request, search plan, job data, analysis, and output through the graph. |
| `interrupt()` | Pauses execution for clarification and search-plan approval. |
| `Command(resume=...)` | Supplies the human response and resumes a paused graph. |
| `MemorySaver` | Checkpoints graph state so an interrupted run can resume on the same `thread_id`. |
| `Send()` | Fans job batches out to parallel skill-extraction workers. |
| `InMemoryStore` | Retains recruiter preferences across separate runs during the process lifetime. |
| Conditional edges | Route the workflow based on missing information, posting volume, and retry limits. |

---

## Analysis Methodology

### Job-posting cleanup and market metrics

Before analysis, postings are deduplicated using both the Adzuna job ID and a fallback signature based on `(title, company, location)`.

The deterministic analytics calculate:

- Recent posting counts for the last **7 days** and **30 days**
- Employers with the highest number of collected postings
- Annualized salary values from hourly or monthly salary figures
- Compensation minimum, 25th percentile, median, 75th percentile, and maximum
- Salary-disclosure rate

### Parallel skill extraction

Unique postings are split into batches of **40**. Each `extract_skill_batch` worker identifies and normalizes skills, then removes duplicate skills within each posting.

Examples of canonicalization include:

- `Postgres` → `PostgreSQL`
- `AI` → `Artificial Intelligence`

The worker outputs are merged during `aggregate_analysis` to produce the overall skill view.

### Salary handling

Salary periods are normalized to annual values so hourly, monthly, and annual amounts can be analyzed on a comparable basis. The report also records whether Adzuna supplied a predicted salary estimate, helping readers distinguish disclosed compensation from modeled estimates.

---

## Output

Each completed run produces a market brief in two formats:

| Format | Intended use |
|---|---|
| **JSON** | Structured output for downstream applications, storage, or further analysis. |
| **Markdown** | Human-readable report for recruiters and hiring stakeholders. |

The brief is validated against the Pydantic `MarketBrief` schema before it is rendered. It includes confidence labels for insights, a hiring outlook, and run notes that explain assumptions or data-quality caveats.

Example hiring requests to try:

```text
Mid-level Data Analyst in Bangalore, Hybrid

Engineer, Texas
```

The first request contains a more complete set of search details. The second is intentionally ambiguous and demonstrates the clarification pause.

---

## Project Structure

```text
talent-market-scout/
├── app/
│   ├── config.py                  # Multi-model LLM setup, fallbacks, and backoff
│   ├── graph/
│   │   ├── state.py               # TypedDict AgentState and BatchWorkerState
│   │   ├── nodes.py               # Graph nodes, Store, Send workers, and interrupts
│   │   └── workflow.py            # StateGraph wiring and conditional routing
│   ├── schemas/
│   │   └── brief.py               # Pydantic output models and Markdown renderer
│   ├── services/
│   │   ├── deduplicator.py        # Job ID and signature-based deduplication
│   │   ├── salary_analyzer.py     # Salary normalization and statistics
│   │   └── skill_extractor.py     # Batched skill extraction and alias merging
│   └── tools/
│       └── adzuna_tool.py         # LangChain tool wrapper for the Adzuna API
├── samples/                       # Sample runs and generated JSON/Markdown briefs
├── cli_runner.py                  # CLI runner and sample generator
├── ui_app.py                      # Streamlit interface with HITL forms
├── .env.example                   # Environment variable template
├── requirements.txt               # Python dependencies
└── README.md
```

---

## Setup and Installation

### 1. Clone the repository

```bash
git clone <your-public-repo-url>
cd talent-market-scout
```

Replace `<your-public-repo-url>` with the URL of your repository.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create your environment file

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Add your API credentials to `.env` as described below.

---

## Configuration

The agent needs an LLM provider key and Adzuna API credentials.

### LLM provider

The default configuration uses Google Gemini, with an OpenAI option available.

| Provider | Environment variable | Configuration described by the project |
|---|---|---|
| Google Gemini | `GOOGLE_API_KEY` | Default: `gemini-4-hydrogen`, with `gemini-3.5-flash-lite` as fallback. |
| OpenAI | `OPENAI_API_KEY` | Uses `gpt-4o-mini`. |

Configure the provider supported by your `app/config.py` setup.

### Adzuna Jobs API

Create API credentials through the [Adzuna Developer Portal](https://developer.adzuna.com/) and add them to `.env`:

```env
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

Your `.env` file should contain the keys required by the provider and API configuration you intend to use. Do not commit real API keys or secrets to version control.

---

## Run the Agent

### Option A: Streamlit web UI (recommended)

```bash
streamlit run ui_app.py
```

The web interface supports interactive demonstrations of the full human-in-the-loop workflow.

1. Enter a hiring request, such as `Mid-level Data Analyst in Bangalore, Hybrid`.
2. Use the sidebar to set a recruiter/user ID and optionally override the preferred reporting currency.
3. Answer clarification questions when the request is incomplete.
4. Review and approve the proposed search plan before the Adzuna search begins.
5. Download the completed market brief as Markdown or JSON.

### Option B: CLI runner

```bash
python cli_runner.py
```

The CLI runner executes both a complete example request and an intentionally ambiguous request. It saves the run transcripts, clarification questions and answers, and final JSON and Markdown briefs in the `samples/` directory.

---

## Confidence Levels

Every insight in the generated brief receives a confidence label based on the number and quality of underlying observations.

| Confidence | Rule |
|---|---|
| **High** | At least 30 relevant postings with direct, non-predicted observations. |
| **Medium** | 15–29 observations, or at least 30 postings where compensation relies on Adzuna-predicted salary estimates. |
| **Low** | Fewer than 15 observations, such as a niche role or a market with limited salary disclosure after the permitted search broadening. |

These labels are intended to communicate how strongly the available data supports an insight. They should not be interpreted as a guarantee that the market estimate is representative of every employer.

---

## Known Limitations

### 1. Truncated job descriptions

The Adzuna search endpoint returns description excerpts of approximately 500 characters rather than complete job descriptions. Skills mentioned later in a full job post may therefore be missed, causing skill demand to be undercounted.

### 2. Sparse salary disclosure and predicted estimates

Salary disclosure varies by market. In markets such as India, only a small share of listings may include salary information (approximately 10% in the observed project context), so compensation ranges can have low confidence. In the US, some Adzuna listings contain algorithmically predicted salary estimates. These are tracked and disclosed in the run notes so that readers can identify when a benchmark relies on modeled values.

### 3. Keyword-based title matching

Adzuna's `what` parameter performs keyword matching rather than strict seniority classification. A query such as `Junior Software Engineer` may return a senior role that happens to mention mentoring junior engineers.

### 4. In-memory checkpointing and preferences

`MemorySaver` and `InMemoryStore` keep state in process memory for local demonstrations. Restarting the Python process clears paused graph threads and saved recruiter preferences. A production deployment should replace these with persistent backends such as `PostgresSaver` and `PostgresStore`.

### 5. Static reference FX rates

Cross-currency reporting uses static reference exchange rates rather than a live foreign-exchange feed. Converted salary figures should therefore be treated as indicative, not as real-time currency valuations.

---

## Notes

- The agent is designed as a recruiter-assist tool: human review is required at the clarification and search-plan approval stages.
- Market findings depend on the postings returned by Adzuna, the selected location and lookback window, and the quality of the available listing data.
- For production use, configure persistent checkpointing and storage, protect API credentials, and review data-retention requirements before deployment.
