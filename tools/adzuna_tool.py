import os
import json
import re
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool

from services.job_cleaner import normalize_adzuna_job

load_dotenv()


class AdzunaSearchInput(BaseModel):
    """Input parameters for searching job postings."""

    query: str = Field(
        description="Job title or keywords."
    )

    location: str = Field(
        description="Location to search. Empty searches the whole country."
    )

    country_code: str = Field(
        default="in",
        description="Two-letter Adzuna country code, such as in or us."
    )

    page: int = Field(default=1, ge=1)

    results_per_page: int = Field(
        default=20,
        ge=1,
        le=50
    )

    max_days_old: int | None = Field(
        default=None,
        ge=1,
        description="Only return postings newer than this many days."
    )


@tool(args_schema=AdzunaSearchInput)
def search_adzuna_jobs(
    query: str,
    location: str,
    country_code: str = "in",
    page: int = 1,
    results_per_page: int = 20,
    max_days_old: int | None = None,
) -> str:
    """
    Search Adzuna for current job postings matching a role and location.
    """

    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")

    if not app_id or not app_key:
        raise ValueError("Adzuna API credentials are missing.")

    country_code = country_code.lower().strip()

    if len(country_code) != 2 or not country_code.isalpha():
        raise ValueError("Invalid Adzuna country code.")

    url = (
        f"https://api.adzuna.com/v1/api/jobs/"
        f"{country_code}/search/{page}"
    )

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "results_per_page": results_per_page,
        "content-type": "application/json",
    }

    if location:
        params["where"] = location

    if max_days_old:
        params["max_days_old"] = max_days_old

    try:
        retry_policy = Retry(
            total=2,
            connect=2,
            read=2,
            status=2,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=frozenset(["GET"]),
            respect_retry_after_header=True,
        )

        session = requests.Session()
        adapter = HTTPAdapter(max_retries=retry_policy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)

        # 10 seconds to connect, 60 seconds to read a slow response.
        response = session.get(
            url,
            params=params,
            timeout=(10, 60),
        )
        response.raise_for_status()
        data = response.json()

    except requests.exceptions.Timeout as error:
        raise RuntimeError("Adzuna API request timed out.") from error

    except requests.exceptions.RequestException as error:
        # The error text contains the request URL, so hide the credentials.
        safe = re.sub(r"(app_id|app_key)=[^&\s]+", r"\1=[REDACTED]", str(error))
        raise RuntimeError(f"Adzuna API request failed: {safe}") from None

    except ValueError as error:
        raise RuntimeError(
            "Adzuna returned invalid JSON."
        ) from error

    raw_jobs = data.get("results", [])
    normalized_jobs = []
    failed_records = 0

    for raw_job in raw_jobs:
        try:
            job = normalize_adzuna_job(raw_job, country_code)
            normalized_jobs.append(job.model_dump(mode="json"))
        except Exception:
            failed_records += 1

    result = {
        "source": "Adzuna",
        "country_code": country_code,
        "search_query": query,
        "search_location": location,
        "page": page,
        "api_reported_matching_jobs": data.get("count", 0),
        "postings_received": len(raw_jobs),
        "postings_normalized": len(normalized_jobs),
        "failed_records": failed_records,
        "jobs": normalized_jobs,
        "important_note": (
            "Do not assume salary values are annual or monthly "
            "when the salary period is unknown."
        ),
    }

    return json.dumps(result, ensure_ascii=False)