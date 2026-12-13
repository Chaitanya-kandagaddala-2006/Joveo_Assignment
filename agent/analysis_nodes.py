import math
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from typing import Literal

from pydantic import BaseModel

from models.schemas import (
    JobPosting,
    SalaryStatistics,
    MarketBrief,
    MarketInsight,
    HiringRecommendation,
)

from llm_client import get_structured_gemini


def percentile(values, percentage):
    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentage
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower

    return ordered[lower] + fraction * (
        ordered[upper] - ordered[lower]
    )


def get_request_data(state):
    request = state.get("request", {})

    if hasattr(request, "model_dump"):
        return request.model_dump()

    return request if isinstance(request, dict) else {}


def safe_number(value):
    if value is None:
        return None

    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def normalize_skill(skill):
    skill = str(skill).strip()

    if not skill:
        return None

    aliases = {
        "python": "Python",
        "sql": "SQL",
        "power bi": "Power BI",
        "machine learning": "Machine Learning",
        "deep learning": "Deep Learning",
        "artificial intelligence": "Artificial Intelligence",
        "excel": "Excel",
        "aws": "AWS",
        "azure": "Azure",
        "gcp": "GCP",
        "nlp": "NLP",
        "llm": "LLM",
        "genai": "Generative AI",
        "generative ai": "Generative AI",
    }

    # The job cleaner already uses the right spelling, so keep it.
    return aliases.get(skill.lower(), skill)


def append_log(state, messages):
    return state.get("execution_log", []) + messages


def unique_preserving_order(items):
    result = []
    seen = set()

    for item in items:
        item = str(item).strip()

        if item and item not in seen:
            seen.add(item)
            result.append(item)

    return result


def plural(count, word):
    return f"{count} {word}{'' if count == 1 else 's'}"


# ---------------------------------------------------------
# Parallel batch analysis (LangGraph Send)
# ---------------------------------------------------------

def prepare_analysis_batches_node(state):
    """Split large posting collections into batches of 100."""

    postings = state.get("postings", [])
    batch_size = 100

    # Parallel Send processing is reserved for collections
    # containing more than 200 postings.
    if len(postings) <= 200:
        batches = []
    else:
        batches = [
            postings[index:index + batch_size]
            for index in range(0, len(postings), batch_size)
        ]

    return {
        "analysis_batches": batches,
        "execution_log": append_log(
            state,
            [
                f"Prepared {len(postings)} postings into "
                f"{len(batches)} parallel analysis batches."
            ],
        ),
    }


def analyze_posting_batch(state):
    """Analyze one posting batch independently."""

    postings = state.get("batch_postings", [])
    companies = set()
    skills = Counter()

    for item in postings:
        if hasattr(item, "model_dump"):
            item = item.model_dump()

        if not isinstance(item, dict):
            continue

        company = str(item.get("company") or "").strip()

        if company and company.lower() != "unknown":
            companies.add(company.casefold())

        job_skills = set()

        for skill in item.get("skills", []) or []:
            normalized = normalize_skill(skill)
            if normalized:
                job_skills.add(normalized)

        for skill in job_skills:
            skills[skill] += 1

    return {
        "batch_results": [
            {
                "batch_index": state.get("batch_index", 0),
                "postings_processed": len(postings),
                "employer_count": len(companies),
                "top_skills": [
                    {"skill": name, "postings": count}
                    for name, count in skills.most_common(15)
                ],
            }
        ]
    }


def dispatch_analysis_batches(state):
    """Dispatch batches in parallel using LangGraph Send."""

    from langgraph.types import Send

    postings = state.get("postings", [])

    if len(postings) <= 200:
        return "calculate_metrics"

    batches = state.get("analysis_batches", [])

    if not batches:
        return "calculate_metrics"

    return [
        Send(
            "analyze_posting_batch",
            {
                "batch_index": index,
                "batch_postings": batch,
            },
        )
        for index, batch in enumerate(batches)
    ]


# ---------------------------------------------------------
# Metrics (all counted in Python from the fetched postings)
# ---------------------------------------------------------

# Fewest disclosed salaries before a median and middle 50% are shown.
MIN_SALARIES_FOR_STATS = 3
# Fewest disclosed salaries before a salary band is suggested.
MIN_SALARIES_FOR_BAND = 5
# Yearly INR pay below this is treated as a monthly or hourly figure.
MIN_YEARLY_INR = 100000
# Salary postings listed as evidence in the report.
MAX_EVIDENCE_LINES = 15


def salary_evidence_line(job, minimum, maximum, currency, period):
    """One traceable line using the currency and period supplied by Adzuna."""

    title = str(job.title or "Untitled").strip()
    company = str(job.company or "Unknown employer").strip()
    line = f"{title}, {company}: {currency} {minimum:,.0f} to {maximum:,.0f} per {period}"

    if job.job_url:
        line += f" ({job.job_url})"

    return line


def calculate_market_metrics_node(state):
    raw_postings = state.get("raw_postings", [])
    normalized = []
    invalid_postings = 0

    for item in raw_postings:
        try:
            job = (
                item if isinstance(item, JobPosting)
                else JobPosting.model_validate(item)
            )
            normalized.append(job)
        except Exception:
            invalid_postings += 1

    request = get_request_data(state)
    currency = str(request.get("currency", "INR")).upper()

    employer_names = {}

    for job in normalized:
        if not job.company:
            continue

        company = job.company.strip()

        if company and company.lower() != "unknown":
            employer_names.setdefault(company.casefold(), company)

    employer_counter = Counter()

    for job in normalized:
        if job.company:
            key = job.company.strip().casefold()

            if key in employer_names:
                employer_counter[employer_names[key]] += 1

    top_employers = [
        {"company": name, "postings": count}
        for name, count in employer_counter.most_common(10)
    ]

    skill_counter = Counter()

    for job in normalized:
        job_skills = {
            normalize_skill(skill)
            for skill in job.skills
            if normalize_skill(skill)
        }

        for skill in job_skills:
            skill_counter[skill] += 1

    top_skills = [
        {"skill": name, "postings": count}
        for name, count in skill_counter.most_common(15)
    ]

    # ---- Salary: only real figures disclosed by the postings ----
    salary_records = []
    excluded = 0

    for job in normalized:
        has_salary = (
            job.salary_min is not None
            or job.salary_max is not None
        )

        if not has_salary:
            continue

        minimum = safe_number(job.salary_min)
        maximum = safe_number(job.salary_max)

        salary_currency = (
            str(job.salary_currency).strip().upper()
            if job.salary_currency else ""
        )

        salary_period = (
            str(job.salary_period).strip().lower()
            if job.salary_period else ""
        )

        if (
            minimum is None
            or maximum is None
            or not salary_currency
            or not salary_period
            or salary_currency != currency
            or minimum <= 0
            or maximum < minimum
        ):
            excluded += 1
            continue

        salary_records.append({
            "minimum": minimum,
            "maximum": maximum,
            "period": salary_period,
            "job": job,
        })

    period_counter = Counter(
        item["period"] for item in salary_records
    )

    selected_period = (
        period_counter.most_common(1)[0][0]
        if period_counter else None
    )

    usable = [
        item for item in salary_records
        if item["period"] == selected_period
    ]

    excluded += len(salary_records) - len(usable)

    midpoints = [
        (item["minimum"] + item["maximum"]) / 2
        for item in usable
    ]

    # A median or middle 50% from 1 or 2 postings would look more
    # reliable than it is, so those are left empty.
    enough_for_stats = len(usable) >= MIN_SALARIES_FOR_STATS

    salary_stats = SalaryStatistics(
        currency=currency,
        period=selected_period or "unknown",
        minimum=min(
            (item["minimum"] for item in usable),
            default=None,
        ),
        percentile_25=percentile(midpoints, 0.25) if enough_for_stats else None,
        median=median(midpoints) if enough_for_stats else None,
        percentile_75=percentile(midpoints, 0.75) if enough_for_stats else None,
        maximum=max(
            (item["maximum"] for item in usable),
            default=None,
        ),
        disclosed_postings=len(usable),
        total_postings=len(normalized),
        disclosure_percentage=round(
            len(usable) / len(normalized) * 100, 2
        ) if normalized else 0.0,
        excluded_salary_records=excluded,
    )

    salary_evidence = [
        salary_evidence_line(
            item["job"], item["minimum"], item["maximum"],
            currency, item["period"]
        )
        for item in usable[:MAX_EVIDENCE_LINES]
    ]

    metrics = {
        "total_unique_postings": len(normalized),
        "invalid_postings": invalid_postings,
        "employer_count": len(employer_names),
        "top_employers": top_employers,
        "top_skills": top_skills,
        "salary": salary_stats.model_dump(),
        "salary_evidence": salary_evidence,
        "parallel_batch_analysis": {
            "batches_processed": len(state.get("batch_results", [])),
            "postings_processed": sum(
                item.get("postings_processed", 0)
                for item in state.get("batch_results", [])
            ),
            "batch_summaries": sorted(
                state.get("batch_results", []),
                key=lambda item: item.get("batch_index", 0),
            ),
        },
    }

    limitations = []

    if invalid_postings:
        limitations.append(
            f"{invalid_postings} invalid job records were excluded."
        )

    if excluded:
        limitations.append(
            f"{excluded} salary records were excluded because "
            "of incomplete, invalid, mismatched, implausible, or "
            "different-period data."
        )

    if not usable:
        limitations.append(
            "No valid salary records were available for statistical analysis."
        )
    elif not enough_for_stats:
        limitations.append(
            f"Only {plural(len(usable), 'posting')} disclosed usable pay, so no "
            f"median or middle 50% is reported (at least "
            f"{MIN_SALARIES_FOR_STATS} are needed)."
        )

    if len(normalized) < 10:
        limitations.append(
            "The retrieved posting sample is small and may not "
            "represent the wider hiring market."
        )

    return {
        "postings": normalized,
        "salary_analysis": salary_stats.model_dump(),
        "employer_analysis": {
            "total_employers": len(employer_names),
            "top_employers": top_employers,
        },
        "skill_analysis": {"top_skills": top_skills},
        "market_metrics": metrics,
        "limitations": unique_preserving_order(
            state.get("limitations", []) + limitations
        ),
        "execution_log": append_log(
            state,
            [
                "Python validated and normalised job postings.",
                "Python calculated employer and skill frequencies.",
                "Python calculated validated salary statistics.",
            ],
        ),
    }


# ---------------------------------------------------------
# Brief generation
# ---------------------------------------------------------

class BriefJudgement(BaseModel):
    """The only parts of the brief that need the model's judgement."""

    suggested_job_title: str
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str


# Confidence thresholds: postings that support a finding.
HIGH_EVIDENCE = 20
MEDIUM_EVIDENCE = 8

CITY_ALIASES = {
    "bangalore": ["bangalore", "bengaluru"],
    "bengaluru": ["bangalore", "bengaluru"],
}


def confidence_for(evidence, widened):
    if evidence >= HIGH_EVIDENCE:
        # Postings from outside the requested area are weaker evidence.
        return "Medium" if widened else "High"

    if evidence >= MEDIUM_EVIDENCE:
        return "Medium"

    return "Low"


def search_scope(request, postings, metadata):
    """Work out whether the search went beyond the requested location."""

    requested = str(request.get("location", ""))
    runs = [item for item in metadata if isinstance(item, dict)]
    first_area = runs[0].get("location", "") if runs else ""

    same_area = [
        item.get("api_reported_matching_jobs", 0) or 0
        for item in runs
        if item.get("location", "") == first_area
    ]
    widened = any(item.get("location", "") != first_area for item in runs)

    city = requested.split(",")[0].strip().lower()
    names = CITY_ALIASES.get(city, [city])

    local = sum(
        any(name in str(job.location or "").lower() for name in names)
        for job in postings
    )

    return widened, max(same_area, default=0), local


def recency_counts(postings):
    ages = []

    for job in postings:
        try:
            posted = datetime.fromisoformat(
                str(job.posted_date).replace("Z", "+00:00")
            )
        except ValueError:
            continue

        if posted.tzinfo is None:
            posted = posted.replace(tzinfo=timezone.utc)

        ages.append((datetime.now(timezone.utc) - posted).days)

    return len(ages), sum(a <= 7 for a in ages), sum(a <= 30 for a in ages)


def build_insights(metrics, salary, postings, widened):
    """Every number in an insight is counted from the postings."""

    total = len(postings)

    if not total:
        return [MarketInsight(
            category="Demand",
            finding="No job postings were found.",
            confidence="Low",
            evidence_count=0,
            explanation="Nothing was retrieved for this search.",
        )]

    insights = []

    def add(category, finding, evidence, explanation):
        insights.append(MarketInsight(
            category=category,
            finding=finding,
            confidence=confidence_for(evidence, widened),
            evidence_count=evidence,
            explanation=explanation,
        ))

    dated, week, month = recency_counts(postings)

    if dated:
        add(
            "Demand",
            f"{month} of {dated} dated postings are from the last 30 days; "
            f"{week} from the last 7.",
            dated,
            "Counted from the posting dates.",
        )

    for item in metrics.get("top_skills", [])[:3]:
        add(
            "Skills",
            f"{item['skill']} appears in {item['postings']} of {total} postings.",
            item["postings"],
            "Each skill is counted once per posting.",
        )

    employers = metrics.get("top_employers", [])

    if employers:
        top = employers[0]
        add(
            "Employers",
            f"{top['company']} has the most postings "
            f"({top['postings']} of {total}).",
            top["postings"],
            "Counted by company name.",
        )

    if salary.median is not None:
        add(
            "Salary",
            f"The median disclosed salary is {salary.currency} "
            f"{salary.median:,.0f} per year.",
            salary.disclosed_postings,
            f"{salary.disclosure_percentage}% of postings disclose pay. "
            "See the salary evidence for the postings behind this.",
        )
    elif salary.disclosed_postings:
        add(
            "Salary",
            f"Only {plural(salary.disclosed_postings, 'posting')} disclosed "
            "usable pay, too few for a reliable median.",
            salary.disclosed_postings,
            f"At least {MIN_SALARIES_FOR_STATS} disclosed salaries are needed.",
        )
    else:
        add(
            "Salary",
            "No usable salary was disclosed.",
            0,
            "A pay range cannot be calculated.",
        )

    return insights


def build_summary(request, postings, salary, metrics, api_total, widened, local):
    role = request.get("role", "this role")
    location = request.get("location", "this location")
    count = len(postings)

    if not count:
        return f"No job postings were found for {role} in {location}."

    first = f"Adzuna reported {api_total:,} matching {role} postings in {location}."

    if widened:
        first += (
            f" Only {api_total:,} matched there, so the search was widened to "
            f"the surrounding region; {count} postings were analysed, "
            f"{local} of them in {location.split(',')[0]}."
        )
    else:
        first += f" {count} postings were analysed."

    skills = [item["skill"] for item in metrics.get("top_skills", [])[:3]]
    second = (
        f" Most requested skills: {', '.join(skills)}." if skills else ""
    )

    if salary.median is not None:
        third = (
            f" The median disclosed salary is {salary.currency} "
            f"{salary.median:,.0f}, from "
            f"{plural(salary.disclosed_postings, 'posting')}."
        )
    elif salary.disclosed_postings:
        third = (
            f" Only {plural(salary.disclosed_postings, 'posting')} disclosed "
            "usable pay, so no median is reported."
        )
    else:
        third = " No usable salary information was disclosed."

    return first + second + third


def build_run_notes(state, request, postings, metadata):
    notes = []
    answers = state.get("clarification_answers", {}) or {}

    if answers:
        notes += [f"Asked: {q} Answer: {a or 'Not answered'}" for q, a in answers.items()]
    else:
        notes.append("No clarifying questions were needed.")

    for item in metadata:
        limit = item.get("max_days_old")
        notes.append(
            f"Searched '{item.get('query')}' in "
            f"{item.get('location') or 'the whole country'}, "
            f"{f'last {limit} days' if limit else 'no date limit'}."
        )

    notes.append(f"Unique postings analysed: {len(postings)}.")

    notes += [f"Assumption: {a}" for a in state.get("assumptions", []) or []]

    if not request.get("seniority"):
        notes.append("Assumption: all seniority levels were included.")

    notes.append(
        "Salary currency and pay period are used only when supplied by Adzuna; "
        "missing values are not inferred."
    )

    return notes


def generate_market_brief_node(state):
    request = get_request_data(state)
    metrics = state.get("market_metrics", {})
    salary_data = metrics.get("salary") or state.get("salary_analysis") or {
        "currency": request.get("currency", "INR"),
        "period": "unknown",
    }
    salary = SalaryStatistics.model_validate(salary_data)
    salary_evidence = metrics.get("salary_evidence", [])
    postings = [
        job if isinstance(job, JobPosting) else JobPosting.model_validate(job)
        for job in state.get("postings", [])
    ]
    metadata = state.get("search_metadata", [])

    role = request.get("role", "Unspecified role")
    location = request.get("location", "Unspecified location")
    currency = request.get("currency", "INR")

    widened, api_total, local = search_scope(request, postings, metadata)
    top_skills = [item["skill"] for item in metrics.get("top_skills", [])][:5]
    insights = build_insights(metrics, salary, postings, widened)
    summary = build_summary(
        request, postings, salary, metrics, api_total, widened, local
    )

    # The metrics step already adds the small-sample warning.
    limitations = list(state.get("limitations", []))
    limitations.append(
        "Adzuna returns shortened job descriptions, so some skills are missed."
    )

    judgement = None
    log_message = "Generated the brief without the model."
    errors = state.get("errors", [])

    if postings:
        prompt = f"""
You are a recruitment market intelligence analyst.
Use ONLY the facts below. Do not invent numbers.

REQUEST: {request}
FACTS: {summary}
TOP SKILLS: {metrics.get('top_skills', [])[:8]}
TOP EMPLOYERS: {metrics.get('top_employers', [])}
SAMPLE TITLES: {[job.title for job in postings[:40]]}
LIMITATIONS: {limitations}

Choose one hiring outlook:
- Favourable: plenty of talent relative to demand; standard pay is competitive.
- Competitive: many employers chasing the same profile.
- Hard to fill: scarce talent or high demand; long time-to-hire or premium pay.
- Few postings mean low demand, not scarce talent. Do not choose "Hard to fill" from a small sample.

Give a one-sentence reason and a job title to advertise.
"""
        try:
            judgement = get_structured_gemini(BriefJudgement).invoke(prompt)
            log_message = "Gemini chose the title and hiring outlook."
        except Exception as error:
            limitations.append(
                "Gemini was unavailable, so the title and outlook are defaults."
            )
            errors = errors + [f"Market brief generation error: {str(error)[:300]}"]

    title = judgement.suggested_job_title if judgement else role
    outlook = judgement.hiring_outlook if judgement else "Competitive"
    reason = (
        judgement.outlook_reason if judgement
        else "There is not enough evidence to judge the outlook reliably."
    )

    if len(postings) < 10:
        outlook = "Competitive"
        reason = (
            "Too few postings to judge the outlook reliably; this is a "
            "default, directional label only."
        )
    elif widened and local < 10:
        reason = f"Directional only, as local evidence is thin. {reason}"

    has_band = (
        salary.disclosed_postings >= MIN_SALARIES_FOR_BAND
        and salary.percentile_25 is not None
    )
    explanation = (
        f"The band is the middle 50% of {salary.disclosed_postings} disclosed salaries."
        if has_band else
        f"No salary band is suggested: only {plural(salary.disclosed_postings, 'posting')} "
        f"disclosed pay, and at least {MIN_SALARIES_FOR_BAND} are needed."
    )

    brief = MarketBrief(
        role=role,
        location=location,
        currency=currency,
        summary=summary,
        total_postings_found=api_total,
        relevant_postings_analysed=len(postings),
        employers=[item["company"] for item in metrics.get("top_employers", [])],
        salary=salary,
        insights=insights,
        recommendations=HiringRecommendation(
            suggested_job_title=title,
            suggested_salary_min=salary.percentile_25 if has_band else None,
            suggested_salary_max=salary.percentile_75 if has_band else None,
            currency=currency,
            salary_period=salary.period if has_band else "unknown",
            top_skills=top_skills,
            explanation=explanation,
        ),
        hiring_outlook=outlook,
        outlook_reason=reason,
        run_notes=build_run_notes(state, request, postings, metadata),
        limitations=unique_preserving_order(limitations),
        salary_evidence=salary_evidence,
    )

    return {
        "market_brief": brief,
        "json_brief": brief.model_dump(mode="json"),
        "markdown_brief": build_markdown_report(brief),
        "limitations": brief.limitations,
        "errors": errors,
        "execution_log": append_log(state, [log_message]),
    }


def show(value):
    if value is None or value == "unknown":
        return "Not available"

    return f"{value:,.0f}" if isinstance(value, float) else value


def build_markdown_report(brief):
    salary = brief.salary

    employers = "\n".join(
        f"- {name}" for name in brief.employers
    ) or "- No employer information available."

    insights = "\n".join(
        f"- **{item.category}:** {item.finding} "
        f"(Confidence: {item.confidence}; Evidence: {item.evidence_count})"
        for item in brief.insights
    ) or "- No market insights available."

    limitations = "\n".join(
        f"- {item}" for item in brief.limitations
    ) or "- No additional limitations reported."

    run_notes = "\n".join(f"- {item}" for item in brief.run_notes)

    evidence = "\n".join(
        f"- {line}" for line in getattr(brief, "salary_evidence", []) or []
    ) or "- No postings disclosed usable pay."

    skills = (
        ", ".join(brief.recommendations.top_skills)
        or "Not available"
    )

    return f"""# Talent Market Intelligence Brief

## Hiring Request

- Role: {brief.role}
- Location: {brief.location}
- Currency: {brief.currency}

## Market Summary

{brief.summary}

## Posting Overview

- API-reported matching postings: {brief.total_postings_found}
- Postings actually analysed: {brief.relevant_postings_analysed}

## Employers

{employers}

## Salary Statistics

- Currency: {salary.currency}
- Period: {show(salary.period)}
- Lowest disclosed: {show(salary.minimum)}
- 25th percentile: {show(salary.percentile_25)}
- Median: {show(salary.median)}
- 75th percentile: {show(salary.percentile_75)}
- Highest disclosed: {show(salary.maximum)}
- Disclosed postings: {salary.disclosed_postings}
- Total postings considered: {salary.total_postings}
- Disclosure percentage: {salary.disclosure_percentage}%
- Excluded salary records: {salary.excluded_salary_records}

## Salary Evidence

Real postings behind the figures above, as returned by Adzuna:

{evidence}

## Market Insights

{insights}

## Hiring Recommendation

- Suggested title: {brief.recommendations.suggested_job_title}
- Suggested salary minimum: {show(brief.recommendations.suggested_salary_min)}
- Suggested salary maximum: {show(brief.recommendations.suggested_salary_max)}
- Salary period: {show(brief.recommendations.salary_period)}
- Top skills: {skills}

{brief.recommendations.explanation}

## Hiring Outlook

**{brief.hiring_outlook}**

{brief.outlook_reason}

## Run Notes

{run_notes}

## Limitations

{limitations}
"""