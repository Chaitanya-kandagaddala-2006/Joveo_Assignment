from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict


# 1. Original hiring request
class HiringRequest(BaseModel):
    role: str = Field(description="Job role to recruit for")
    location: str = Field(description="Target hiring location")
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = None
    currency: str = "INR"
    employment_type: Optional[str] = None
    additional_details: Optional[str] = None
    target_postings: int = Field(default=50, ge=10, le=400)
    country_code: Optional[str] = None


# 2. Clarification questions
class ClarificationQuestion(BaseModel):
    question: str
    reason: str


class ClarificationResponse(BaseModel):
    needs_clarification: bool
    questions: list[ClarificationQuestion] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


# 3. Search plan
class SearchPlan(BaseModel):
    search_titles: list[str]
    location: str
    country_code: str = "in"
    date_range_days: int = 30
    target_postings: int = 50
    currency: str = "INR"
    approved: bool = False
    search_reasoning: str = ""


# 4. Normalised job posting
class JobPosting(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: Optional[str] = None
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    description: str = ""
    job_url: Optional[str] = None

    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None

    posted_date: Optional[str] = None
    skills: list[str] = Field(default_factory=list)

    source: str = "adzuna"


# 5. Salary analysis
class SalaryStatistics(BaseModel):
    currency: str
    period: str
    minimum: Optional[float] = None
    percentile_25: Optional[float] = None
    median: Optional[float] = None
    percentile_75: Optional[float] = None
    maximum: Optional[float] = None
    disclosed_postings: int = 0
    total_postings: int = 0
    disclosure_percentage: float = 0.0
    excluded_salary_records: int = 0


# 6. Individual market insight
class MarketInsight(BaseModel):
    category: str
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    evidence_count: int
    explanation: str


# 7. Hiring recommendations
class HiringRecommendation(BaseModel):
    suggested_job_title: str
    suggested_salary_min: Optional[float] = None
    suggested_salary_max: Optional[float] = None
    currency: str = "INR"
    salary_period: str = "year"
    top_skills: list[str] = Field(default_factory=list)
    explanation: str


# 8. Final market brief
class MarketBrief(BaseModel):
    role: str
    location: str
    currency: str

    summary: str

    total_postings_found: int
    relevant_postings_analysed: int
    employers: list[str] = Field(default_factory=list)

    salary: SalaryStatistics
    insights: list[MarketInsight]

    recommendations: HiringRecommendation

    hiring_outlook: Literal[
        "Favourable",
        "Competitive",
        "Hard to fill"
    ]

    outlook_reason: str

    run_notes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    salary_evidence: list[str] = Field(default_factory=list)