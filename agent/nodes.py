from agent.state import TalentScoutState
from llm_client import get_structured_gemini
from models.schemas import ClarificationResponse
from langgraph.types import interrupt


def clarification_assessment_node(state: TalentScoutState):
    """
    Use Gemini to determine whether a hiring request
    has enough information to begin a job search.
    """

    request = state.get("request", {})

    if hasattr(request, "model_dump"):
        request = request.model_dump()

    prompt = f"""
    You are an intelligent recruitment market intelligence agent.

    Your task is to determine whether a hiring request has enough
    information to START searching for relevant job postings.

    STRICT DECISION RULES:

    RULE 1: CLEAR REQUESTS

    A specific job role and a usable geographic location are
    sufficient to begin searching.

    Examples:
    - Data Analyst in Bangalore, India
    - Python Developer in Hyderabad, India
    - Machine Learning Engineer in Bengaluru, India
    - Software Engineer in Texas, USA

    For these requests:
    needs_clarification = false
    questions = []

    RULE 2: AMBIGUOUS REQUESTS

    Ask clarification questions when essential information
    is missing.

    Examples:
    - Engineer in Texas: engineering discipline is missing.
    - Developer: job role and location are missing.
    - Analyst in India: analyst specialization is missing.

    For these requests:
    needs_clarification = true

    RULE 3: OPTIONAL INFORMATION

    Do NOT demand the following before starting a search:
    - Seniority
    - Salary expectations
    - Employment type
    - Work mode
    - Specific skills

    These can be handled through reasonable, explicitly
    labelled search assumptions.

    RULE 4: QUESTION QUALITY

    Ask only targeted questions that materially improve
    the relevance of job search results.

    Never invent hiring requirements.

    Hiring request:
    {request}

    Return a valid ClarificationResponse.
    """

    llm = get_structured_gemini(ClarificationResponse)

    result = llm.invoke(prompt)

    # The brief allows one to three questions.
    questions = result.questions[:3]

    return {
        "needs_clarification": result.needs_clarification and bool(questions),
        "clarification_questions": [
            question.model_dump()
            for question in questions
        ],
        "assumptions": result.assumptions,
        "execution_log": [
            "Gemini completed hiring request clarity assessment."
        ],
    }


def clarification_router(state: TalentScoutState):
    """Route the request based on its clarity."""

    if state.get("needs_clarification", False):
        return "ask_human"

    return "skip_clarification"


def human_clarification_node(state: TalentScoutState):
    """
    Pause execution and wait for human answers.
    Resume using Command(resume=...).
    """

    questions = state.get("clarification_questions", [])

    answers = interrupt({
        "message": "Additional hiring information is required.",
        "questions": questions,
    })

    # Keep each answer with its question, so the planner has the context.
    labels = {
        f"answer_{index}": question["question"]
        for index, question in enumerate(questions, start=1)
    }
    answers = {labels.get(key, key): value for key, value in answers.items()}

    return {
        "clarification_answers": answers,
        "execution_log": [
            "Human clarification received successfully."
        ],
    }