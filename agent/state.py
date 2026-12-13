
from typing import TypedDict, Optional, Any, Annotated
import operator

from models.schemas import (
    HiringRequest,
    ClarificationQuestion,
    JobPosting,
    MarketBrief
)


class TalentScoutState(TypedDict, total=False):

    # Original hiring request
    request: dict[str, Any]

    # Human clarification
    needs_clarification: bool
    clarification_questions: list[ClarificationQuestion]
    clarification_answers: dict[str, str]
    assumptions: list[str]

    # Search planning
    search_plan: Optional[dict[str, Any]]
    search_plan_approved: bool

    # Jobs retrieval
    raw_postings: list[dict[str, Any]]
    postings: list[JobPosting]
    search_attempt: int
    max_retries: int
    enough_postings: bool
    search_metadata: list[dict[str, Any]]

    # Analysis
    salary_analysis: dict[str, Any]
    skill_analysis: dict[str, Any]
    employer_analysis: dict[str, Any]
    market_metrics: dict[str, Any]

    # Batch processing
    analysis_batches: list[list[JobPosting]]
    batch_postings: list[JobPosting]
    batch_index: int
    batch_results: Annotated[list[dict[str, Any]], operator.add]

    # Final output
    market_brief: Optional[MarketBrief]
    markdown_brief: Optional[str]
    json_brief: Optional[dict[str, Any]]

    # Execution tracking
    run_id: str
    execution_log: list[str]
    errors: list[str]
    limitations: list[str]

