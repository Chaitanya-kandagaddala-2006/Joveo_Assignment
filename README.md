# Joveo Talent Market Scout

## Overview

Joveo Talent Market Scout is an AI-powered tool that helps recruiters and hiring teams understand the job market before creating a job description or planning a hiring process.

A user enters details about the role they want to hire for, such as the job title, location and other hiring preferences. The application searches for relevant job postings, studies the information available in those postings and prepares a market report.

The report helps answer questions such as:

- How many relevant job postings were found?
- Which skills are most commonly requested?
- Which employers are hiring for similar roles?
- What salary information has actually been disclosed?
- How recent are the available job postings?
- What job title and salary range could be considered when planning the role?

The application is built with Python, Streamlit, LangGraph, Gemini and the Adzuna Jobs API.

## Live Demo

Try the deployed application here: https://joveo-assignment-611d.onrender.com

## Main Features

### 1. Hiring request

The user provides the role and hiring requirements through the Streamlit interface.

The application can use saved preferences to make repeat searches easier.

### 2. Clarification and search-plan approval

If the request needs more information, the agent can ask clarification questions.

It then prepares a search plan containing the job titles and search filters. The user can review the plan before the job search continues.

This gives the user control over what the agent searches for.

### 3. Job-posting collection

The application uses the Adzuna Jobs API to retrieve job postings.

It can search across multiple planned job titles and fetch consecutive result pages. If the initial search does not collect enough postings, the workflow can widen the search.

Duplicate postings are removed before the analysis.

### 4. Skills and employer analysis

The retrieved postings are processed to identify commonly requested skills and employers.

The application counts these findings from the collected postings rather than relying on a language model to invent statistics.

### 5. Salary analysis

Salary information is handled separately so that missing or unclear figures are not presented as reliable market data.

The application:

- Uses salary figures supplied by the job postings.
- Checks that both salary limits, currency and pay period are available.
- Checks that the salary values are valid.
- Includes only records matching the currency requested by the user.
- Does not guess missing salary periods or convert currencies.
- Shows salary evidence from the original postings where available.

A median and middle-50% statistics require at least three usable salary records. A suggested salary band requires at least five usable records.

If there is not enough reliable salary information, the application displays that a salary band is unavailable instead of making up a figure.

The report also shows the number of postings with usable salary information and the salary records excluded from the calculation.

### 6. Market insights and hiring outlook

The application prepares findings based on the retrieved job postings.

Gemini is used for selected language-based judgements, such as suggesting a job title and describing the hiring outlook. The numerical findings are calculated in Python from the collected data.

If there are too few postings, the application avoids presenting a strong hiring-outlook conclusion.

### 7. Parallel batch analysis

When more than 200 postings are collected, the workflow splits them into batches of up to 100 postings. LangGraph's Send API processes these batches in parallel. For 200 or fewer postings, the workflow calculates the metrics directly without creating parallel batches.

The results are combined before the final market report is generated.

### 8. Reports and saved information

The application generates:

- `market_brief.md` - a readable market report.
- `market_brief.json` - structured report data.
- `run_details.json` - technical information about the run.

The application also uses SQLite for workflow checkpoints and saved hiring preferences.
### 9. Long-Term Memory Using LangGraph Store

The application uses LangGraph's SQLite Store to maintain information across independent workflow runs.

It remembers:
- User preferences such as currency, seniority, work mode and employment type.
- Recent job searches.
- Hiring preferences associated with specific role and location combinations.
- Run counts and timestamps for saved hiring preferences.

The SQLite Store is separate from the SQLite checkpointer. The checkpointer manages workflow state, while the Store maintains reusable information across different runs.

Saved preferences are retrieved when a user starts another search, reducing the need to enter the same information repeatedly.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| LangGraph | Agent workflow and control flow |
| Gemini | Search planning and selected language-based analysis |
| Adzuna Jobs API | Job-posting data |
| Pydantic | Structured data validation |
| SQLite | Workflow checkpoints and saved preferences |
| Pandas and NumPy | Data handling |
| Pytest | Automated tests |

## Project Structure

```text
Joveo_Assignment/
|
|-- app/
|   |-- streamlit_app.py       # Streamlit application
|
|-- agent/
|   |-- graph.py               # Main LangGraph workflow
|   |-- state.py               # Shared workflow state
|   |-- nodes.py               # Clarification steps
|   |-- routing.py             # Workflow routing
|   |-- search_nodes.py        # Search planning and job retrieval
|   |-- analysis_nodes.py      # Metrics and report generation
|   |-- memory.py              # Saved hiring preferences
|   |-- prompts.py             # Model instructions
|
|-- analysis/
|   |-- batch_processor.py     # Batch analysis support
|
|-- models/
|   |-- schemas.py             # Pydantic data models
|
|-- services/
|   |-- job_cleaner.py         # Job-data cleaning
|   |-- deduplicator.py        # Duplicate removal
|   
|
|-- tools/
|   |-- adzuna_tool.py         # Adzuna API integration
|
|
|-- samples/
|   |-- clear_run/             # Example completed run
|   |-- ambiguous_run/         # Example run requiring clarification
|
|-- data/                      # Local SQLite databases and sample data
|-- .streamlit/                # Streamlit configuration
|-- config.py                  # Application configuration
|-- llm_client.py              # Gemini client setup
|-- run_agent.py               # Command-line workflow entry point
|-- main.py                    # Project entry point
|-- requirements.txt           # Python dependencies
|-- .env.example               # Example environment configuration
|-- README.md                  # Project guide
|-- writeup.md                 # Detailed project explanation
```

## Setup and Installation

### Requirements

- Python 3.12 
- A Gemini API key.
- Adzuna API application ID and key.
- Internet access for API requests.

### 1. Clone the repository

```bash
git clone https://github.com/Chaitanya-kandagaddala-2006/Joveo_Assignment.git
cd Joveo_Assignment
```

### 2. Create a virtual environment

```bash
python -m venv joveo_env
```

Activate it on Windows:

```powershell
.\joveo_env\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your own API credentials.

The application uses these environment variables:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API access |
| `ADZUNA_APP_ID` | Adzuna application ID |
| `ADZUNA_APP_KEY` | Adzuna application key |
| `LLM_PROVIDER` | Language-model provider |
| `GEMINI_MODEL` | Gemini model name |
| `ADZUNA_COUNTRY` | Default Adzuna country code |
| `MIN_POSTINGS_TARGET` | Minimum posting target |
| `MAX_SEARCH_RETRIES` | Maximum search retries |
| `DEFAULT_CURRENCY` | Default salary currency |

Never upload your real `.env` file or API credentials to GitHub.

### 5. Start the application

Run the Streamlit interface:

```bash
streamlit run app/streamlit_app.py
```

To run the command-line workflow instead:

```bash
python run_agent.py
```

## Example Runs

The `samples/` directory contains example outputs from two different types of runs:

- `samples/clear_run/` - an example where the hiring request is clear enough to proceed.
- `samples/ambiguous_run/` - an example where the request needs clarification.

Each example includes a Markdown report, JSON report and run details.

These examples help users understand the expected output without making a new API request.



The test suite includes graph workflow checks, salary calculations and edge cases.

## Limitations

- The results depend on the job postings returned by Adzuna.
- Some postings do not include salary information.
- Job descriptions returned by the API may be shortened, so some skills may not be detected.
- The number of postings found may be different from the number actually analysed.
- A widened search may include postings from surrounding locations.
- Hiring outlooks are directional findings, not guaranteed predictions.
- Gemini and Adzuna API access require valid credentials and may be subject to service limits.
- Saved SQLite data is local to the application environment unless persistent storage is configured.

## Project Goal

The goal of Joveo Talent Market Scout is to make early hiring research easier to understand and more evidence-based.

Instead of manually checking many job postings, a recruiter can provide a hiring request, review the search plan and receive a structured summary of the available market information.

