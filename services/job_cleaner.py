import re
from datetime import datetime

from models.schemas import JobPosting


# Each skill lists the spellings that count as the same skill.
SKILL_ALIASES = {
    "Python": ["python"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "Statistics": ["statistics", "statistical analysis"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Spark": ["spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Java": ["java"],
    "C++": ["c++"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Communication": ["communication"],
    "Data Visualization": ["data visualization", "data visualisation"],
    "ETL": ["etl"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "LLM": ["llm", "llms", "large language model", "large language models"],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
}

# Matched with exact case, to avoid "R&D" or "you will excel".
CASE_SENSITIVE_SKILLS = {
    "R": r"(?<![A-Za-z0-9&])R(?![A-Za-z0-9&+#'-])",
    "Excel": r"(?<![A-Za-z0-9])(?:MS |Microsoft )?Excel(?![A-Za-z0-9])(?! (?:in|at)\b)",
}


def extract_skills(description: str) -> list[str]:
    """Return each recognised skill once per posting."""

    text = description.lower()
    found = []

    for skill, aliases in SKILL_ALIASES.items():
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text)
            for alias in aliases
        ):
            found.append(skill)

    for skill, pattern in CASE_SENSITIVE_SKILLS.items():
        if re.search(pattern, description):
            found.append(skill)

    return found


COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD",
    "de": "EUR", "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR",
    "at": "EUR", "be": "EUR",
}


def normalize_posted_date(value) -> str | None:
    """
    Always return posted_date as a string.
    JobPosting expects a string, not a datetime object.
    """

    if value is None or value == "":
        return None

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, str):
        try:
            parsed_date = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
            return parsed_date.isoformat()
        except ValueError:
            # Preserve the original date if parsing is unsuccessful.
            return value

    return str(value)


def normalize_adzuna_job(job: dict, country_code: str = "in") -> JobPosting:
    """Convert one raw Adzuna posting into our Pydantic schema."""

    company_data = job.get("company") or {}
    location_data = job.get("location") or {}

    description = job.get("description") or ""

    # Never infer currency or pay period. Use only fields supplied by Adzuna.
    currency_value = job.get("salary_currency")
    currency = (
        str(currency_value).strip().upper()
        if currency_value not in (None, "")
        else None
    )

    salary_min = job.get("salary_min")
    salary_max = job.get("salary_max")

    # Zero means the salary was not stated.
    salary_min = salary_min or None
    salary_max = salary_max or None

    # Exclude Adzuna-predicted values; retain only employer-disclosed figures.
    predicted = job.get("salary_is_predicted", "0")
    if predicted is True or str(predicted).strip() == "1":
        salary_min = salary_max = None

    period_value = job.get("salary_period")
    salary_period = (
        str(period_value).strip().lower()
        if period_value not in (None, "")
        else None
    )

    # CRITICAL FIX: guarantee a string or None.
    posted_date = normalize_posted_date(job.get("created"))

    payload = {
        "job_id": str(job.get("id", "")),
        "title": job.get("title") or "Unknown",
        "company": company_data.get("display_name") or "Unknown",
        "location": location_data.get("display_name") or "Unknown",
        "description": description,
        "job_url": job.get("redirect_url") or "",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": currency,
        "salary_period": salary_period,
        "posted_date": posted_date,
        "skills": extract_skills(description),
        "source": "Adzuna",
    }

    # Retain only fields defined in JobPosting.
    available_fields = JobPosting.model_fields.keys()

    payload = {
        key: value
        for key, value in payload.items()
        if key in available_fields
    }

    return JobPosting.model_validate(payload)