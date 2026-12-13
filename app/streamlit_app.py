import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import html
import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from agent.graph import build_graph
from agent.memory import (
    save_hiring_memory,
    load_user_preferences,
    save_user_preferences,
)
from models.schemas import HiringRequest
from run_agent import save_run_artifacts


DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_PATH = DATA_DIR / "checkpoints.sqlite"
MEMORY_PATH = DATA_DIR / "joveo_memory.sqlite"

WORK_MODE_LABELS = {"remote": "Remote", "hybrid": "Hybrid", "onsite": "On-site"}
DEPTHS = {"Quick (50)": 50, "Standard (150)": 150, "Deep (400)": 400}
COUNTRIES = {
    "India": "in",
    "United States": "us",
    "United Kingdom": "gb",
    "Canada": "ca",
    "Australia": "au",
    "Singapore": "sg",
    "Germany": "de",
    "France": "fr",
}


st.set_page_config(
    page_title="Joveo Talent Market Scout",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Styles (colours for inputs come from .streamlit/config.toml)
# ---------------------------------------------------------

st.markdown("""
<style>
.block-container { max-width: 1240px; padding-top: 2.6rem; padding-bottom: 3rem; }
section[data-testid="stSidebar"] { border-right: 1px solid #e2e8f0; }
div[data-testid="stForm"] { background: #fff; border-color: #e2e8f0; border-radius: 14px; }
section[data-testid="stSidebar"] div[data-testid="stForm"] { border: 0; padding: 0; }

.topbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }
.topbar .title { font-size: 26px; font-weight: 800; color: #0f172a; letter-spacing: -.4px; }
.topbar .sub { font-size: 14px; color: #64748b; }

.steps { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 18px; }
.step { background: #fff; border: 1px solid #e2e8f0; border-top: 4px solid #cbd5e1; border-radius: 10px; padding: 9px 12px; font-size: 13px; font-weight: 600; color: #64748b; }
.step.done { border-top-color: #10b981; color: #047857; }
.step.active { border-top-color: #4f46e5; color: #4338ca; background: #eef2ff; }
.step.error { border-top-color: #ef4444; color: #b91c1c; background: #fef2f2; }

.head { background: #fff; border: 1px solid #e2e8f0; border-left: 6px solid #4f46e5; border-radius: 14px; padding: 18px 22px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }
.head .role { font-size: 24px; font-weight: 800; color: #0f172a; }
.head .meta { color: #64748b; font-size: 14px; }
.badge { border-radius: 999px; padding: 8px 18px; font-weight: 800; font-size: 14px; }
.good { background: #dcfce7; color: #166534; }
.warn { background: #fef3c7; color: #92400e; }
.bad { background: #fee2e2; color: #991b1b; }
.neutral { background: #e2e8f0; color: #334155; }

.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 14px; }
.kpi { border-radius: 14px; padding: 16px 18px; border: 1px solid; }
.kpi span { display: block; font-size: 13px; font-weight: 600; color: #475569; }
.kpi strong { font-size: 30px; font-weight: 800; color: #0f172a; }
.blue { background: #eff6ff; border-color: #bfdbfe; }
.violet { background: #f5f3ff; border-color: #ddd6fe; }
.green { background: #ecfdf5; border-color: #a7f3d0; }
.amber { background: #fffbeb; border-color: #fde68a; }

.card { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px; color: #1e293b; line-height: 1.65; }
.card .label { font-size: 12.5px; font-weight: 800; letter-spacing: .8px; text-transform: uppercase; color: #4f46e5; margin-bottom: 10px; }
.big { font-size: 28px; font-weight: 800; color: #0f172a; line-height: 1.3; }
.muted { color: #64748b; font-size: 13.5px; }
.line { display: flex; justify-content: space-between; gap: 14px; padding: 7px 0; border-bottom: 1px solid #f1f5f9; font-size: 14px; }
.line span { color: #64748b; }
.line b { text-align: right; }
.bar { height: 8px; background: #e2e8f0; border-radius: 99px; overflow: hidden; margin: 10px 0 4px; }
.bar i { display: block; height: 100%; background: #4f46e5; }
.pill { display: inline-block; background: #eef2ff; color: #3730a3; border: 1px solid #c7d2fe; border-radius: 999px; padding: 6px 14px; margin: 0 6px 8px 0; font-weight: 700; font-size: 13.5px; }
.tablewrap { overflow-x: auto; }
.card table { width: 100%; border-collapse: collapse; font-size: 14px; }
.card th, .card td { border: 0; border-bottom: 1px solid #f1f5f9; padding: 10px 8px; text-align: left; vertical-align: top; }
.card th { color: #64748b; font-size: 12.5px; background: #f8fafc; }
.chip { display: inline-block; border-radius: 999px; padding: 2px 11px; font-size: 12.5px; font-weight: 700; }

@media (max-width: 800px) { .steps { grid-template-columns: repeat(2, 1fr); } }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def esc(value):
    """Escape dynamic text for HTML; '$' is encoded to avoid LaTeX rendering."""
    return html.escape(str(value)).replace("$", "&#36;")


def card(label, body):
    st.markdown(
        f'<div class="card"><div class="label">{label}</div>{body}</div>',
        unsafe_allow_html=True,
    )


def lines(rows):
    return "".join(
        f'<div class="line"><span>{esc(k)}</span><b>{esc(v)}</b></div>'
        for k, v in rows
    )


def pretty_skill(name):
    fixes = {
        "generative ai": "Generative AI", "agentic ai": "Agentic AI",
        "llm": "LLMs", "llms": "LLMs", "langgraph": "LangGraph",
        "langchain": "LangChain", "pytorch": "PyTorch", "sql": "SQL", "aws": "AWS",
    }
    return fixes.get(str(name).strip().lower(), str(name))


def safe_error_message(error):
    """Redact Adzuna credentials from displayed exception messages."""
    return re.sub(
        r"([?&](?:app_key|app_id)=)[^&\s]+",
        r"\1[REDACTED]",
        str(error),
        flags=re.IGNORECASE,
    )


def read_preferences(user_id):
    """Read a user's saved preferences from the memory database."""
    if not MEMORY_PATH.exists():
        return {}

    connection = sqlite3.connect(str(MEMORY_PATH))
    try:
        store = SqliteStore(connection)
        store.setup()
        return load_user_preferences(store, user_id)
    except Exception:
        return {}
    finally:
        connection.close()


def pick(options, saved):
    """Index of a saved value in a list of options, or 0."""
    return options.index(saved) if saved in options else 0


# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------

defaults = {
    "thread_id": None,
    "request_data": None,
    "pending_interrupt": None,
    "final_result": None,
    "output_dir": None,
    "workflow_error": None,
    "error_stage": None,
    "questions_answers": [],
    "approved_plan": {},
    "user_id": "guest",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------
# LangGraph execution
# ---------------------------------------------------------

def invoke_workflow(resume_payload=None):
    """Start or resume the same persistent LangGraph thread."""

    st.session_state.workflow_error = None
    st.session_state.error_stage = None

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = st.session_state.thread_id
    request_data = st.session_state.request_data
    config = {"configurable": {"thread_id": run_id}}

    with SqliteSaver.from_conn_string(str(CHECKPOINT_PATH)) as checkpointer:
        memory_connection = sqlite3.connect(str(MEMORY_PATH))

        try:
            memory_store = SqliteStore(memory_connection)
            memory_store.setup()
            memory_connection.commit()

            graph = build_graph(checkpointer=checkpointer, store=memory_store)

            if resume_payload is None:
                initial_state = {
                    "request": request_data,
                    "search_attempt": 0,
                    "max_retries": 2,
                    "run_id": run_id,
                    "clarification_answers": {},
                    "execution_log": [],
                    "errors": [],
                    "limitations": [],
                }
                result = graph.invoke(initial_state, config=config)
            else:
                result = graph.invoke(Command(resume=resume_payload), config=config)

            interrupts = result.get("__interrupt__", [])

            if interrupts:
                st.session_state.pending_interrupt = interrupts[0].value
                st.session_state.final_result = None
                return

            save_hiring_memory(memory_store, request_data, run_id)
            save_user_preferences(
                memory_store, st.session_state.user_id, request_data
            )

            output_dir = OUTPUTS_DIR / run_id
            save_run_artifacts(
                result=result,
                request=request_data,
                run_id=run_id,
                output_dir=output_dir,
            )

            st.session_state.pending_interrupt = None
            st.session_state.final_result = result
            st.session_state.output_dir = str(output_dir)

        finally:
            memory_connection.close()


def run_step(spinner_text, error_stage, resume_payload=None):
    """Run one workflow step, then redraw the page with the new state."""
    try:
        with st.spinner(spinner_text):
            invoke_workflow(resume_payload)
    except Exception as exc:
        st.session_state.workflow_error = safe_error_message(exc)
        st.session_state.error_stage = error_stage
    st.rerun()


# ---------------------------------------------------------
# Sidebar: hiring request
# ---------------------------------------------------------

with st.sidebar:
    st.markdown("### 🎯 New hiring request")
    st.caption("Fields marked * are required.")

    user_id = st.text_input(
        "Your name (saves your preferences)",
        value=st.session_state.user_id,
    )
    prefs = read_preferences(user_id)
    uid = user_id.strip().casefold() or "guest"

    if prefs.get("recent_searches"):
        st.caption("Recent: " + " · ".join(prefs["recent_searches"][:3]))
    if prefs:
        st.success("Saved preferences loaded.", icon="🧠")

    seniority_options = ["Not specified", "Entry-Level", "Junior", "Mid-Level", "Senior", "Lead"]
    work_mode_options = ["Not specified", "Remote", "Hybrid", "On-site"]
    employment_options = ["Not specified", "Full-time", "Part-time", "Contract", "Internship"]
    currency_options = ["INR", "USD", "GBP", "EUR", "CAD", "AUD"]

    with st.form("hiring_request_form"):
        role = st.text_input("Job role *", placeholder="e.g. Data Scientist")

        saved_country = next(
            (name for name, code in COUNTRIES.items()
             if code == prefs.get("country_code")),
            None,
        )
        country = st.selectbox(
            "Country *", list(COUNTRIES),
            index=pick(list(COUNTRIES), saved_country),
            key=f"country_{uid}",
        )
        city = st.text_input(
            "City or state (optional)",
            placeholder="e.g. Hyderabad (leave empty for the whole country)",
        )

        seniority = st.selectbox(
            "Seniority", seniority_options,
            index=pick(seniority_options, prefs.get("seniority")),
            key=f"seniority_{uid}",
        )
        work_mode = st.selectbox(
            "Work mode", work_mode_options,
            index=pick(work_mode_options, WORK_MODE_LABELS.get(prefs.get("work_mode"))),
            key=f"work_mode_{uid}",
        )
        employment_type = st.selectbox(
            "Employment type", employment_options,
            index=pick(employment_options, prefs.get("employment_type")),
            key=f"employment_{uid}",
        )
        currency = st.selectbox(
            "Salary currency", currency_options,
            index=pick(currency_options, prefs.get("currency")),
            key=f"currency_{uid}",
        )
        depth = st.selectbox(
            "Search depth", list(DEPTHS), index=1,
            help="Deep fetches up to 400 postings per title and uses parallel batch analysis above 200.",
        )
        additional_details = st.text_area(
            "Skills and preferences",
            placeholder="e.g. Python, SQL, 2+ years, LLM applications",
        )
        start_clicked = st.form_submit_button(
            "Analyse market", type="primary", use_container_width=True
        )


# ---------------------------------------------------------
# Header and progress
# ---------------------------------------------------------

st.markdown(
    '<div class="topbar"><div>'
    '<div class="title">Talent Market Scout</div>'
    '<div class="sub">Demand, pay, skills and hiring outlook from real job postings</div>'
    '</div></div>',
    unsafe_allow_html=True,
)

steps_slot = st.empty()


def render_steps():
    pending = st.session_state.pending_interrupt
    failed = st.session_state.workflow_error

    if st.session_state.final_result is not None:
        active = 6
    elif failed:
        active = st.session_state.error_stage or 4
    elif pending and pending.get("type") == "search_plan_approval":
        active = 3
    elif pending or st.session_state.thread_id:
        active = 2
    else:
        active = 1

    cells = ""
    names = ["Request", "Clarification", "Plan approval", "Job search", "Market brief"]

    for index, name in enumerate(names, start=1):
        if index < active:
            css, mark = "step done", "✓"
        elif index == active:
            css, mark = ("step error", "!") if failed else ("step active", index)
        else:
            css, mark = "step", index
        cells += f'<div class="{css}">{mark} &nbsp;{name}</div>'

    steps_slot.markdown(f'<div class="steps">{cells}</div>', unsafe_allow_html=True)


render_steps()


# ---------------------------------------------------------
# Start a new analysis
# ---------------------------------------------------------

if start_clicked:
    city_clean = city.strip()
    if city_clean.lower().endswith(country.lower()):
        city_clean = city_clean[: -len(country)].rstrip(", ").strip()
    full_location = f"{city_clean}, {country}" if city_clean else country

    if not role.strip():
        st.error("Please provide a job role.")
    else:
        try:
            request = HiringRequest(
                role=role.strip(),
                location=full_location,
                country_code=COUNTRIES[country],
                currency=currency,
                seniority=None if seniority == "Not specified" else seniority,
                work_mode=(
                    None if work_mode == "Not specified"
                    else work_mode.lower().replace("-", "")
                ),
                employment_type=(
                    None if employment_type == "Not specified" else employment_type
                ),
                additional_details=additional_details.strip() or None,
                target_postings=DEPTHS[depth],
            )
        except Exception as exc:
            st.error(f"Invalid request: {safe_error_message(exc)}")
        else:
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.user_id = user_id.strip() or "guest"
            st.session_state.request_data = request.model_dump(mode="json")
            st.session_state.pending_interrupt = None
            st.session_state.final_result = None
            st.session_state.output_dir = None
            st.session_state.questions_answers = []
            st.session_state.approved_plan = {}
            run_step("Reading your request and preparing the search...", 2)


if st.session_state.workflow_error:
    st.error(f"Workflow error: {st.session_state.workflow_error}")


pending = st.session_state.pending_interrupt
result = st.session_state.final_result


# ---------------------------------------------------------
# Welcome screen
# ---------------------------------------------------------

if not st.session_state.thread_id:
    st.info("Enter a role and country in the sidebar, then select **Analyse market**.")

    previews = [
        ("📈 Demand", "Matching postings, postings analysed and the employers hiring."),
        ("💰 Compensation", "Median, middle 50% and how many postings disclose pay."),
        ("🧠 Skills", "The skills to lead your job description with."),
    ]

    for column, (label, text) in zip(st.columns(3), previews):
        with column:
            card(label, text)


# ---------------------------------------------------------
# Human-in-the-loop: clarification
# ---------------------------------------------------------

elif pending and pending.get("type") != "search_plan_approval":
    st.subheader("A quick question before we search")
    st.warning(pending.get("message", "The agent needs additional information."))

    questions = pending.get("questions", [])

    with st.form("clarification_form"):
        answers = {}
        asked = []

        for index, question in enumerate(questions, start=1):
            if isinstance(question, dict):
                question_text = question.get("question", "")
                reason = question.get("reason", "")
            else:
                question_text, reason = str(question), ""

            answers[f"answer_{index}"] = st.text_input(
                f"{index}. {question_text}",
                key=f"clarification_{st.session_state.thread_id}_{index}",
            )
            asked.append((question_text, f"answer_{index}"))

            if reason:
                st.caption(reason)

        if not questions:
            answers["clarification_1"] = st.text_input(
                "Please provide the missing hiring information."
            )
            asked.append(("Missing hiring information", "clarification_1"))

        submitted = st.form_submit_button(
            "Submit and continue", type="primary", use_container_width=True
        )

    if submitted:
        if not any(str(value).strip() for value in answers.values()):
            st.error("Please provide at least one answer.")
        else:
            st.session_state.questions_answers += [
                (text, answers[key] or "Not answered") for text, key in asked
            ]
            run_step("Resuming the workflow...", 2, answers)


# ---------------------------------------------------------
# Human-in-the-loop: search-plan approval
# ---------------------------------------------------------

elif pending:
    st.subheader("Review the search plan")
    st.caption("Check the titles and filters before job postings are retrieved.")

    plan = pending.get("search_plan", {})

    with st.form("search_plan_form"):
        titles_text = st.text_area(
            "Search titles (one per line)",
            value="\n".join(plan.get("search_titles", [])),
            height=140,
        )

        col1, col2 = st.columns(2)
        with col1:
            plan_location = st.text_input(
                "Search location", value=plan.get("location", "")
            )
            plan_currency = st.text_input("Currency", value=plan.get("currency", "INR"))
        with col2:
            country_code = st.text_input(
                "Country code", value=plan.get("country_code", "in"), max_chars=2
            )
            date_range_days = st.number_input(
                "Date range (days)",
                min_value=1,
                max_value=365,
                value=int(plan.get("date_range_days", 30)),
            )

        st.caption(
            f"Target postings: {plan.get('target_postings', 50)} "
            "(set by the search depth you chose)."
        )

        reasoning = st.text_area(
            "Search reasoning", value=plan.get("search_reasoning", "")
        )

        col1, col2 = st.columns(2)
        approve_clicked = col1.form_submit_button(
            "Approve original plan", type="primary", use_container_width=True
        )
        edit_clicked = col2.form_submit_button(
            "Save edits and approve", use_container_width=True
        )

    if approve_clicked:
        st.session_state.approved_plan = plan
        run_step("Searching and analysing job postings...", 4, {"action": "approve"})

    elif edit_clicked:
        titles = [t.strip() for t in titles_text.splitlines() if t.strip()]

        if not titles:
            st.error("At least one search title is required.")
        elif not plan_location.strip():
            st.error("Search location cannot be empty.")
        elif len(country_code.strip()) != 2:
            st.error("Country code must contain two letters.")
        else:
            edits = {
                "search_titles": titles,
                "location": plan_location.strip(),
                "country_code": country_code.strip().lower(),
                "currency": plan_currency.strip().upper(),
                "date_range_days": int(date_range_days),
                "search_reasoning": reasoning.strip(),
            }
            st.session_state.approved_plan = {**plan, **edits}
            run_step(
                "Searching and analysing job postings...",
                4,
                {"action": "edit", "edits": edits},
            )


# ---------------------------------------------------------
# Results dashboard
# ---------------------------------------------------------

elif result is not None:
    brief = result.get("market_brief")

    if hasattr(brief, "model_dump"):
        brief = brief.model_dump(mode="json")

    if not isinstance(brief, dict):
        brief = {}
        st.warning("The run finished without a structured market brief.")

    request_data = st.session_state.request_data or {}
    salary = brief.get("salary", {}) or {}
    recommendation = brief.get("recommendations", {}) or {}
    employers = brief.get("employers", []) or []
    insights = brief.get("insights", []) or []
    limitations = brief.get("limitations", []) or []
    total = brief.get("total_postings_found", 0) or 0
    analysed = brief.get("relevant_postings_analysed", 0) or 0
    disclosed = salary.get("disclosed_postings", 0) or 0
    disclosure = salary.get("disclosure_percentage", 0) or 0
    code = salary.get("currency") or request_data.get("currency") or ""
    outlook = brief.get("hiring_outlook") or "Not available"
    tone = {"favourable": "good", "competitive": "warn", "hard to fill": "bad"}.get(
        str(outlook).lower(), "neutral"
    )

    def money(value):
        if isinstance(value, (int, float)):
            return f"{code} {value:,.0f}".strip()
        return "Not available"

    # Header with the hiring outlook
    meta = " · ".join(
        esc(x) for x in [
            request_data.get("location"),
            request_data.get("seniority"),
            request_data.get("employment_type"),
        ] if x
    )
    st.markdown(
        '<div class="head"><div>'
        f'<div class="role">{esc(request_data.get("role", "Market brief"))}</div>'
        f'<div class="meta">{meta}</div></div>'
        f'<div class="badge {tone}">Outlook: {esc(outlook)}</div></div>',
        unsafe_allow_html=True,
    )

    # Key numbers
    kpis = [
        ("blue", "Matching postings", f"{total:,}"),
        ("violet", "Postings analysed", f"{analysed:,}"),
        ("green", "Employers listed", f"{len(employers):,}"),
        ("amber", "Pay disclosure", f"{disclosure:g}%"),
    ]
    st.markdown(
        '<div class="kpis">' + "".join(
            f'<div class="kpi {css}"><span>{label}</span><strong>{value}</strong></div>'
            for css, label, value in kpis
        ) + "</div>",
        unsafe_allow_html=True,
    )

    # 1. Summary
    card(
        "Summary",
        f'{esc(brief.get("summary", "No summary available."))}'
        f'<div class="muted" style="margin-top:8px"><b>Why "{esc(outlook)}":</b> '
        f'{esc(brief.get("outlook_reason", "No reason given."))}</div>',
    )

    # 2. Recommendation and compensation
    left, right = st.columns(2)

    with left:
        def band_value(*names):
            return next(
                (recommendation[n] for n in names if recommendation.get(n) is not None),
                None,
            )

        low = band_value("suggested_salary_minimum", "suggested_salary_min", "salary_min")
        high = band_value("suggested_salary_maximum", "suggested_salary_max", "salary_max")
        band = (
            f"{money(low)} to {money(high)}"
            if low is not None and high is not None
            else "Not enough pay data to suggest a band"
        )
        skills = "".join(
            f'<span class="pill">{esc(pretty_skill(s))}</span>'
            for s in recommendation.get("top_skills", []) or []
        ) or '<span class="muted">No skills identified.</span>'

        card(
            "Recommendation",
            '<div class="muted">Suggested job title</div>'
            f'<div class="big">{esc(recommendation.get("suggested_job_title", "Not available"))}</div>'
            + lines([("Salary band", band)])
            + '<div class="muted" style="margin:10px 0 6px">Skills to lead the job description with</div>'
            + skills
            + f'<div style="margin-top:6px">{esc(recommendation.get("explanation", ""))}</div>',
        )

    with right:
        median = salary.get("median")
        p25, p75 = salary.get("percentile_25"), salary.get("percentile_75")
        period = salary.get("period")
        period = "Not stated" if period in (None, "unknown") else period

        body = (
            f'<div class="muted">Median salary</div><div class="big">{esc(money(median))}</div>'
            + lines([
                ("Middle 50%", f"{money(p25)} to {money(p75)}"
                    if p25 is not None and p75 is not None else "Not available"),
                ("Lowest", money(salary.get("minimum"))),
                ("Highest", money(salary.get("maximum"))),
                ("Currency and period", f"{code or 'N/A'}, {period}"),
                ("Records excluded", salary.get("excluded_salary_records", 0)),
            ])
            + f'<div class="bar"><i style="width:{min(max(float(disclosure), 0), 100)}%"></i></div>'
            + f'<div class="muted">{disclosed} of {analysed} postings had usable pay data.</div>'
        )
        card("Compensation", body)
        evidence_lines = brief.get("salary_evidence", []) or []
        if evidence_lines:
            with st.expander(f"Salary evidence ({len(evidence_lines)} postings)"):
                for line in evidence_lines:
                    st.markdown("- " + line.replace("$", "\\$"))

    # Posting age, counted from the dates on the retrieved postings
    ages = []
    for posting in result.get("postings", []) or []:
        if hasattr(posting, "model_dump"):
            posting = posting.model_dump()
        try:
            posted = datetime.fromisoformat(
                str(posting.get("posted_date")).replace("Z", "+00:00")
            )
        except ValueError:
            continue
        if posted.tzinfo is None:
            posted = posted.replace(tzinfo=timezone.utc)
        ages.append((datetime.now(timezone.utc) - posted).days)

    left, right = st.columns(2)

    with left:
        if ages:
            card("How recent are the postings", lines([
                (label, f"{sum(age <= days for age in ages)} of {len(ages)}")
                for label, days in [
                    ("Last 7 days", 7), ("Last 30 days", 30), ("Last 90 days", 90)
                ]
            ]))

    with right:
        batch_info = (
            (result.get("market_metrics", {}) or {})
            .get("parallel_batch_analysis", {}) or {}
        )
        batches = batch_info.get("batches_processed", 0)

        if batches:
            card("Parallel batch analysis", lines([
                ("Batches run in parallel (Send)", batches),
                ("Postings processed in batches", batch_info.get("postings_processed", 0)),
            ]) + '<div class="muted" style="margin-top:8px">Used because more than 200 postings were fetched.</div>')
        else:
            card(
                "Parallel batch analysis",
                '<div class="muted">Not needed: 200 postings or fewer were '
                "analysed. Batching starts above 200 postings.</div>",
            )

    # 3. Insights
    rows = ""
    for insight in insights:
        confidence = str(insight.get("confidence", "N/A"))
        chip = {"high": "good", "medium": "warn", "low": "bad"}.get(
            confidence.lower(), "neutral"
        )
        rows += (
            f'<tr><td><b>{esc(insight.get("category", "Insight"))}</b></td>'
            f'<td>{esc(insight.get("finding", ""))}'
            f'<div class="muted">{esc(insight.get("explanation", ""))}</div></td>'
            f'<td><span class="chip {chip}">{esc(confidence)}</span></td>'
            f'<td>{esc(insight.get("evidence_count", 0))}</td></tr>'
        )

    card(
        "Insights",
        '<div class="tablewrap"><table><tr><th>Area</th><th>Finding</th>'
        f'<th>Confidence</th><th>Postings</th></tr>{rows}</table></div>'
        if rows else "No insights were generated.",
    )

    # 4. Employers and run notes
    left, right = st.columns(2)

    with left:
        card(
            "Employers hiring",
            "".join(f'<div class="line"><b style="text-align:left">{esc(e)}</b></div>' for e in employers)
            or "No employer information available.",
        )

    with right:
        plan = result.get("search_plan") or st.session_state.approved_plan or {}
        if hasattr(plan, "model_dump"):
            plan = plan.model_dump(mode="json")

        notes = "".join(
            f'<div>• {esc(n)}</div>' for n in brief.get("run_notes", []) or []
        ) or '<div class="muted">No run notes recorded.</div>'

        if plan.get("search_reasoning"):
            notes += f'<div class="muted" style="margin-top:10px"><b>Search reasoning:</b> {esc(plan["search_reasoning"])}</div>'

        card("Run notes", notes)

    if limitations:
        card("Data quality and limitations",
             "".join(f"<div>• {esc(item)}</div>" for item in limitations))

    # 5. Downloads and full report
    if st.session_state.output_dir:
        output_path = Path(st.session_state.output_dir)
        files = [
            ("Download Markdown", "market_brief.md", "text/markdown"),
            ("Download JSON", "market_brief.json", "application/json"),
        ]
        for column, (label, name, mime) in zip(st.columns(2), files):
            path = output_path / name
            if path.exists():
                column.download_button(
                    label, data=path.read_bytes(), file_name=name,
                    mime=mime, use_container_width=True,
                )

        if result.get("markdown_brief"):
            with st.expander("Full written report"):
                st.markdown(str(result["markdown_brief"]).replace("$", "\\$"))

        details_path = output_path / "run_details.json"
        if details_path.exists():
            with st.expander("Technical run details"):
                st.json(json.loads(details_path.read_text(encoding="utf-8")))


elif not st.session_state.workflow_error:
    st.info("Submit the request again to restart the analysis.")


render_steps()