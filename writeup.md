# Joveo Talent Market Scout
## Technical Write-up

### 1. Architecture

Joveo Talent Market Scout is an AI-assisted application that helps recruiters explore job-market trends for a given role and location.

The application uses **LangGraph StateGraph** to manage the workflow through separate nodes for request understanding, clarification, search planning, job retrieval and analysis. A shared typed state carries information between nodes, while conditional edges control workflow transitions.

Gemini assists with request understanding, search planning and selected language-based judgements. Job postings are retrieved from the Adzuna API through a LangChain tool with structured input validation.

Python handles data cleaning, deduplication, skill and employer counts, and salary calculations. Skill extraction currently uses predefined keywords and aliases. Pydantic models validate structured data and the final market brief.

For searches with more than 200 postings, LangGraph's Send API distributes processing across batches of up to 100. SQLite is used for workflow checkpointing and storing reusable preferences.

### 2. Human-in-the-loop

The application includes two approval stages:

- **Clarification:** When a request is unclear, LangGraph's `interrupt()` pauses the workflow and asks the user for more information. The workflow resumes using `Command(resume=...)`.
- **Search-plan approval:** The user reviews the proposed job titles, location, date range and target number of postings before job retrieval begins.

A SQLite-backed checkpointer preserves workflow state using a thread ID, allowing interrupted workflows to resume without restarting the entire process.

### 3. Failure Modes and Limitations

- **Incomplete descriptions:** Shortened job descriptions can result in missed skills and requirements.
- **Missing salary data:** Many postings do not disclose complete salary information. Records with missing or invalid salary metadata are excluded, which can prevent reliable salary estimates.
- **Limited coverage:** Adzuna may not represent the entire job market. Results depend on the selected titles, location and date range.
- **Small samples:** A limited number of unique postings can make skill frequencies and hiring outlooks less reliable.
- **API and model failures:** API limits, request failures or unsuitable model responses can affect results. Retry and fallback handling reduce these risks but cannot eliminate them.

The report presents search details, assumptions and limitations to help users interpret the results. Hiring outlooks are directional assessments, not guaranteed predictions.

### 4. Further Scope

The current implementation provides an end-to-end workflow for collecting and analysing job-market data, with human approval, structured outputs and persistent workflow state.

The design can also be extended to support additional job-data sources, more detailed skill and salary segmentation, and broader market coverage. Evaluation across larger datasets and varied hiring requests can further establish the consistency and reliability of the insights.

The focus remains on making market analysis transparent, practical and useful for hiring decisions.
