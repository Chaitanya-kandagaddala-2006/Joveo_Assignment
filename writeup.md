# Joveo Talent Market Scout
## Technical Write-up

### 1. Architecture

Joveo Talent Market Scout is an AI-assisted application that helps recruiters understand the job market for a particular role and location.

The application uses **LangGraph StateGraph** to manage the workflow. Each step is handled by a separate node, such as understanding the request, asking clarification questions, preparing a search plan, retrieving jobs and analysing the results.

A shared typed state carries information between these nodes. Conditional edges control the next step depending on the user's input and the number of job postings collected.

Gemini helps understand hiring requests, prepare search plans and make selected language-based judgements. The Adzuna API provides job-posting data through a LangChain tool with a Pydantic input schema.

Python handles data cleaning, duplicate removal, skill and employer counts, and salary calculations. Pydantic models validate the structured data and final market brief. This separation keeps numerical results based on actual collected data instead of asking the language model to calculate them.

For larger searches, collections containing more than 200 postings are divided into batches of up to 100. LangGraph's Send API processes these batches in parallel. SQLite stores workflow checkpoints and reusable hiring preferences.

### 2. Human-in-the-loop

The application includes two approval stages.

First, if the hiring request is unclear, the workflow uses LangGraph's `interrupt()` to pause and ask the user a clarification question. The user's answer is supplied using `Command(resume=...)`, allowing the workflow to continue with the clarified request.

Second, the agent prepares a search plan containing job titles, location, date range and target number of postings. The user reviews and approves this plan before the search begins.

A SQLite-backed checkpointer preserves the workflow state using the same thread ID. This allows a paused workflow to resume instead of starting the entire process again.

### 3. Failure Modes

The application has some limitations:

- **Incomplete job descriptions:** Adzuna may return shortened descriptions, so some skills and requirements can be missed.
- **Missing salary information:** Many postings do not disclose salaries. Invalid, incomplete or mismatched salary records are excluded, which can leave too little data for a reliable salary band.
- **Limited market coverage:** Adzuna results may not represent every available job. Search results also depend on the selected titles, location and date range.
- **Small samples:** A low number of unique postings can make skill frequencies and hiring outlook less reliable.
- **API and model failures:** Adzuna requests can fail or reach usage limits. Gemini can return an unsuitable judgement or fail to produce the expected structured output. Retries and fallback handling reduce, but do not completely remove, these risks.

The report includes assumptions, search details and limitations to help users interpret the results. Hiring outlooks are directional, not guaranteed predictions.

### 4. What's Next

With more development time, I would improve the project in these areas:

- Add more job-data sources to improve market coverage.
- Improve job-description extraction to identify more skills and experience requirements.
- Add stronger duplicate detection across different job websites.
- Improve salary analysis by separating experience levels, job types and locations.
- Add more automated tests for API failures, interrupted workflows and low-data scenarios.
- Use persistent database storage for reliable deployment and long-term preference history.
- Add monitoring to track API failures, model usage, response time and analysis quality.

The main goal is to make the results more reliable, easier to understand and useful for real hiring decisions.
