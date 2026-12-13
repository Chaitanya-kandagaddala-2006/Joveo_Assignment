import json
import time

from langgraph.types import interrupt
from langgraph.runtime import Runtime
from agent.memory import retrieve_hiring_memory

from agent.state import TalentScoutState
from models.schemas import SearchPlan
from llm_client import get_structured_gemini, get_gemini
from tools.adzuna_tool import search_adzuna_jobs
from services.deduplicator import deduplicate_jobs

PAGE_SIZE = 50
MAX_PAGES = 8                      # 8 x 50 = up to 400 postings per title
MAX_TARGET = PAGE_SIZE * MAX_PAGES
MAX_TITLES_PER_ATTEMPT = 4         # search up to 4 planned titles per attempt
PAGE_TRIES = 3                     # tries per page before giving up


def get_request_data(state):
    """Convert HiringRequest into a normal Python dictionary."""

    request = state.get("request", {})

    if hasattr(request, "model_dump"):
        return request.model_dump()

    return request


def create_search_plan_node(state: TalentScoutState, runtime: Runtime | None = None):
    """Generate a structured job-search plan using Gemini."""

    request = get_request_data(state)
    answers = state.get("clarification_answers", {})
    assumptions = state.get("assumptions", [])

    try:
        target = int(request.get("target_postings") or 50)
    except (TypeError, ValueError):
        target = 50
    target = max(10, min(target, MAX_TARGET))

    memory_context = None
    if runtime is not None and runtime.store is not None:
        memory_context = retrieve_hiring_memory(
            runtime.store,
            request
        )

    prompt = f"""
You are a recruitment market intelligence search planner.

Create a practical Adzuna job search plan.

HIRING REQUEST:
{json.dumps(request, default=str)}

HUMAN CLARIFICATION ANSWERS:
{json.dumps(answers, default=str)}

EXISTING ASSUMPTIONS:
{json.dumps(assumptions, default=str)}

RELEVANT PERSISTENT MEMORY:
{json.dumps(memory_context, default=str)}

MEMORY RULES:
- Treat the current hiring request as authoritative.
- Use remembered preferences only when they are relevant and not contradicted.
- Never replace the current role, location, currency, or explicit requirements.
- Do not invent requirements from missing memory fields.

RULES:
1. Generate 3 to 4 relevant job title variations.
2. Preserve the requested location.
3. Use the country_code from the hiring request when it is given.
   Otherwise choose it from the requested country (India: 'in',
   United States: 'us'). Do not assume India for a US location.
4. Preserve the requested currency from the hiring request.
   - India generally uses INR.
   - United States generally uses USD.
   - Never convert salary values without an explicit exchange rate.
5. Set target_postings to {target}.
6. Do not invent hiring requirements.
7. Include a concise explanation of the search strategy.
8. Do not treat optional seniority or work mode as mandatory
   unless supplied in the request.

Return a valid SearchPlan.
"""

    llm = get_structured_gemini(SearchPlan)
    plan = llm.invoke(prompt)

    plan_data = plan.model_dump()
    # The user's chosen search depth always wins over the model's number.
    plan_data["target_postings"] = target

    # The country picked by the user always wins over the model's guess.
    chosen_country = str(request.get("country_code") or "").strip().lower()
    if len(chosen_country) == 2:
        plan_data["country_code"] = chosen_country

    return {
        "search_plan": plan_data,
        "search_plan_approved": False,
        "search_attempt": 0,
        "max_retries": 2,
        "execution_log": [
            "Gemini generated the structured job search plan.",
            "Retrieved matching persistent hiring memory." if memory_context else "No matching persistent hiring memory found."
        ],
    }


COUNTRY_NAMES = {
    "india", "usa", "us", "united states", "united states of america",
    "uk", "united kingdom", "canada", "australia", "singapore",
    "germany", "france",
}


def adzuna_location(location: str) -> str:
    """Adzuna already searches one country, so drop the country name."""
    parts = [part.strip() for part in location.split(",") if part.strip()]

    if parts and parts[-1].lower() in COUNTRY_NAMES:
        parts = parts[:-1]

    return ", ".join(parts)


def fetch_pages(search_args, target, have_previous):
    """Fetch consecutive Adzuna pages until the target is met or data runs out."""

    target = max(1, min(int(target or 50), MAX_TARGET))
    pages_wanted = min(MAX_PAGES, -(-target // PAGE_SIZE))

    jobs, notes = [], []
    first = {}
    received = normalized = failed = pages_fetched = 0

    for page in range(1, pages_wanted + 1):
        data = None
        last_error = None

        # A slow page gets several tries before the fetch gives up.
        for try_number in range(PAGE_TRIES):
            try:
                data = json.loads(search_adzuna_jobs.invoke({
                    **search_args,
                    "page": page,
                    "results_per_page": PAGE_SIZE,
                }))
                break
            except RuntimeError as error:
                last_error = error
                time.sleep(2 * (try_number + 1))

        if data is None:
            # Nothing at all to show: let the graph report the failure.
            if page == 1 and not have_previous:
                raise last_error
            notes.append(f"Fetching stopped at page {page}: {last_error}")
            break

        if page == 1:
            first = data

        pages_fetched += 1
        batch = data.get("jobs", [])
        jobs.extend(batch)
        received += data.get("postings_received", 0)
        normalized += data.get("postings_normalized", 0)
        failed += data.get("failed_records", 0)

        # A short page means Adzuna has no more results.
        if data.get("postings_received", 0) < PAGE_SIZE or len(jobs) >= target:
            break

        time.sleep(0.4)  # stay under Adzuna's rate limit

    summary = {
        "api_reported_matching_jobs": first.get("api_reported_matching_jobs", 0),
        "postings_received": received,
        "postings_normalized": normalized,
        "failed_records": failed,
        "pages_fetched": pages_fetched,
    }

    return jobs, summary, notes


def adzuna_search_node(state: TalentScoutState):
    """
    Ask Gemini to call the Adzuna tool, then search every planned title.
    """

    plan = state.get("search_plan")

    if not plan:
        raise ValueError("Search plan is missing.")

    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()

    titles = plan.get("search_titles", [])
    location = plan.get("location", "")
    country_code = plan.get("country_code", "in").lower()
    target = plan.get("target_postings", 50)

    if not titles or not location:
        raise ValueError("Search plan has no titles or location.")

    attempt = state.get("search_attempt", 0)
    where = adzuna_location(location)
    max_days_old = plan.get("date_range_days", 30)
    broadening = None

    # Each retry widens the search: first the dates, then the area.
    if attempt == 1:
        max_days_old *= 3
        broadening = f"Widened the date range to {max_days_old} days."
    elif attempt >= 2:
        max_days_old = None

    location_rule = f"Location: {where or 'whole country'}"

    if attempt >= 2:
        location_rule = (
            f"Too few postings were found in {where or 'this area'}. For the "
            "location argument, give only the name of the state or region "
            "that contains it."
        )

    previous_metadata = state.get("search_metadata", [])
    tried = [item.get("query") for item in previous_metadata]

    llm_with_tools = get_gemini().bind_tools([search_adzuna_jobs])

    response = llm_with_tools.invoke(
        f"""
Search Adzuna for real job postings.

You MUST call the search_adzuna_jobs tool once.
Choose the query from these job titles: {json.dumps(titles)}
Titles already searched: {json.dumps(tried)}
Prefer the title most likely to add new, relevant postings.
{location_rule}

Do not invent job postings.
"""
    )

    tool_calls = response.tool_calls

    if not tool_calls:
        raise RuntimeError("Gemini did not request the Adzuna search tool.")

    call = tool_calls[0]

    if call["name"] != search_adzuna_jobs.name:
        raise RuntimeError(f"Unexpected tool requested: {call['name']}")

    # The model picks the first title; the approved plan fixes everything else.
    query = call.get("args", {}).get("query")

    if query not in titles:
        query = titles[min(attempt, len(titles) - 1)]

    # Last retry: search the surrounding region chosen by the model.
    if attempt >= 2:
        city = where
        region = adzuna_location(str(call.get("args", {}).get("location", "")))

        if region and region.lower() != city.lower():
            where = region
        else:
            where = ""

        broadening = (
            f"Widened the search from {city or location} to "
            f"{where or 'the whole country'} with no date limit, so not every "
            f"posting is from {city or location}."
        )

    print(f"\nAdzuna search attempt: {attempt + 1}")
    print(f"Country: {country_code}")
    print(f"Location: {where or 'whole country'}")

    previous_jobs = state.get("raw_postings", [])
    limitations = list(state.get("limitations", []))

    # The model's chosen title goes first, then the other planned titles.
    ordered_titles = ([query] + [t for t in titles if t != query])[
        :MAX_TITLES_PER_ATTEMPT
    ]

    all_jobs = previous_jobs
    retrieved_count = 0
    pages_total = 0
    new_metadata = []

    for index, title in enumerate(ordered_titles):
        remaining = target - len(all_jobs)

        # Stop once the target is met (the first title always runs).
        if index > 0 and remaining <= 0:
            break

        print(f"Search query: {title}")

        jobs, summary, notes = fetch_pages(
            {
                "query": title,
                "location": where,
                "country_code": country_code,
                "max_days_old": max_days_old,
            },
            target if index == 0 else remaining,
            # Only the very first fetch may fail the run.
            have_previous=bool(all_jobs) or index > 0,
        )

        limitations.extend(notes)
        retrieved_count += len(jobs)
        pages_total += summary["pages_fetched"]
        all_jobs = deduplicate_jobs(all_jobs + jobs)

        new_metadata.append({
            "query": title,
            "location": where,
            "max_days_old": max_days_old,
            **summary,
        })

    if broadening:
        limitations.append(broadening)

    current_attempt = attempt + 1

    return {
        "raw_postings": all_jobs,
        "postings": all_jobs,
        "search_attempt": current_attempt,
        "search_metadata": previous_metadata + new_metadata,
        "limitations": limitations,
        "execution_log": [
            f"Adzuna search attempt {current_attempt} completed "
            f"({len(new_metadata)} titles, {pages_total} pages).",
            f"Retrieved {retrieved_count} normalized postings.",
            f"Unique postings accumulated: {len(all_jobs)}.",
        ],
    }


def search_sufficiency_router(state: TalentScoutState):
    """
    Decide whether enough postings have been collected.
    Permit no more than two retries.
    """

    plan = state.get("search_plan")

    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()

    target = plan.get("target_postings", 50) if plan else 50

    # Avoid endless searching for a large target.
    minimum_required = min(10, target)

    postings = state.get("raw_postings", [])

    if len(postings) >= minimum_required:
        return "sufficient"

    attempt = state.get("search_attempt", 0)
    max_retries = state.get("max_retries", 2)

    if attempt <= max_retries:
        return "retry"

    return "insufficient"


def approve_search_plan_node(state: TalentScoutState):
    """Pause for human review of the generated search plan."""

    plan = state.get("search_plan")

    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()

    if not plan:
        raise ValueError("Search plan is missing.")

    response = interrupt({
        "type": "search_plan_approval",
        "message": "Review the proposed search plan before fetching jobs.",
        "search_plan": plan,
        "allowed_actions": ["approve", "edit"],
    })

    if not isinstance(response, dict):
        raise ValueError("Invalid approval response.")

    action = response.get("action")

    if action == "approve":
        approved_plan = plan

    elif action == "edit":
        edits = response.get("edits", {})

        if not isinstance(edits, dict):
            raise ValueError("Edits must be a dictionary.")

        approved_plan = {**plan, **edits}

    else:
        raise ValueError("Action must be approve or edit.")

    approved_plan = SearchPlan.model_validate({
        **approved_plan,
        "approved": True,
    })

    if not approved_plan.search_titles or not approved_plan.location:
        raise ValueError("Approved plan requires search titles and location.")

    return {
        "search_plan": approved_plan.model_dump(),
        "search_plan_approved": True,
        "execution_log": ["Human reviewed and approved the search plan."],
    }