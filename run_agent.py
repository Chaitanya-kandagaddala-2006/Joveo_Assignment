import argparse
import json
import sqlite3
import uuid
from pathlib import Path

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


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUTS_DIR = BASE_DIR / "outputs"

DEPTHS = {"1": 50, "2": 150, "3": 400}


def make_json_safe(value):
    """Convert Pydantic models and nested values into JSON-safe data."""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    return value


def collect_human_answers(interrupts):
    """Handle clarification and search-plan approval interruptions."""

    for index, interrupt_item in enumerate(interrupts, start=1):
        data = getattr(interrupt_item, "value", interrupt_item)

        if not isinstance(data, dict):
            data = {}

        if data.get("type") == "search_plan_approval":
            plan = data.get("search_plan", {})

            print("\n" + "=" * 60)
            print("SEARCH PLAN APPROVAL REQUIRED")
            print("=" * 60)
            print(json.dumps(plan, indent=2, ensure_ascii=False))

            while True:
                print("\n1. Approve search plan")
                print("2. Edit search plan")

                choice = input("Choose 1 or 2: ").strip()

                if choice == "1":
                    return {"action": "approve"}

                if choice == "2":
                    print('Example: {"date_range_days": 60}')
                    raw = input("Enter JSON edits: ").strip()

                    try:
                        edits = json.loads(raw)
                        if isinstance(edits, dict):
                            return {"action": "edit", "edits": edits}
                        print("Enter a JSON object.")
                    except json.JSONDecodeError as exc:
                        print(f"Invalid JSON: {exc}")

        print("\n" + "=" * 55)
        print("HUMAN CLARIFICATION REQUIRED")
        print("=" * 55)
        print(data.get("message", ""))

        answers = {}
        questions = data.get("questions", [])

        for question_index, question in enumerate(questions, start=1):
            if isinstance(question, dict):
                question_text = question.get("question", "")
                reason = question.get("reason", "")
            else:
                question_text = str(question)
                reason = ""

            print(f"\nQuestion {question_index}: {question_text}")
            if reason:
                print(f"Reason: {reason}")

            answers[f"answer_{question_index}"] = input("Your answer: ").strip()

        if not questions:
            answers[f"clarification_{index}"] = input(
                "Please provide the missing hiring information: "
            ).strip()

        return answers

    return {}


def save_run_artifacts(result, request, run_id, output_dir):
    """Save the final JSON report, Markdown report and run details."""

    output_dir.mkdir(parents=True, exist_ok=True)

    market_brief = result.get("market_brief")
    json_brief = result.get("json_brief")
    markdown_brief = result.get("markdown_brief")

    if json_brief is None and market_brief is not None:
        json_brief = make_json_safe(market_brief)

    if json_brief is None:
        json_brief = {}

    json_brief = make_json_safe(json_brief)

    with (output_dir / "market_brief.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            json_brief, file, indent=4, ensure_ascii=False, default=str
        )

    if markdown_brief is None:
        markdown_brief = (
            "# Talent Market Intelligence Brief\n\n"
            "Markdown report was not generated."
        )

    with (output_dir / "market_brief.md").open(
        "w", encoding="utf-8"
    ) as file:
        file.write(str(markdown_brief))

    run_details = {
        "run_id": run_id,
        "request": request,
        "clarification_questions": result.get("clarification_questions", []),
        "clarification_answers": result.get("clarification_answers", {}),
        "assumptions": result.get("assumptions", []),
        "search_plan": result.get("search_plan"),
        "search_attempts": result.get("search_attempt", 0),
        "search_metadata": result.get("search_metadata", []),
        "parallel_batch_analysis": (
            result.get("market_metrics", {}) or {}
        ).get("parallel_batch_analysis"),
        "execution_log": result.get("execution_log", []),
        "errors": result.get("errors", []),
        "limitations": result.get("limitations", []),
    }

    with (output_dir / "run_details.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            make_json_safe(run_details),
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print("\n" + "=" * 55)
    print("REPORTS SAVED SUCCESSFULLY")
    print("=" * 55)
    print(f"Output folder: {output_dir}")
    print("1. market_brief.json")
    print("2. market_brief.md")
    print("3. run_details.json")


def read_saved_preferences(user_id):
    """Load saved preferences for a user, if the memory database exists."""

    memory_path = DATA_DIR / "joveo_memory.sqlite"

    if not memory_path.exists():
        return {}

    connection = sqlite3.connect(str(memory_path))
    try:
        store = SqliteStore(connection)
        store.setup()
        return load_user_preferences(store, user_id)
    except Exception:
        return {}
    finally:
        connection.close()


def get_hiring_request(user_id):
    """Collect the initial hiring request from the user."""

    prefs = read_saved_preferences(user_id)

    if prefs:
        print("\nSaved preferences loaded:")
        print(f"  Currency: {prefs.get('currency', 'INR')}")
        for item in prefs.get("recent_searches", [])[:3]:
            print(f"  Recent search: {item}")

    role = input("\nEnter the job role: ").strip()
    while not role:
        role = input("Job role cannot be empty. Enter role: ").strip()

    location = input(
        "Enter the location (for example Bangalore, India): "
    ).strip()
    while not location:
        location = input(
            "Location cannot be empty. Enter location: "
        ).strip()

    saved_country = prefs.get("country_code") or ""
    country_code = input(
        "Country code (in, us, gb, ca, au, sg, de, fr) "
        f"[{saved_country or 'let the planner decide'}]: "
    ).strip().lower() or saved_country

    if len(country_code) != 2:
        country_code = None

    default_currency = prefs.get("currency", "INR")
    currency = input(
        f"Enter salary currency [{default_currency}]: "
    ).strip().upper() or default_currency

    depth = input(
        "Search depth: 1 = Quick (50), 2 = Standard (150), "
        "3 = Deep (400) [2]: "
    ).strip() or "2"

    additional_details = input(
        "Additional hiring details (optional): "
    ).strip()

    return HiringRequest(
        role=role,
        location=location,
        country_code=country_code,
        currency=currency,
        seniority=prefs.get("seniority"),
        work_mode=prefs.get("work_mode"),
        employment_type=prefs.get("employment_type"),
        additional_details=additional_details or None,
        target_postings=DEPTHS.get(depth, 150),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Joveo Talent Market Scout Agent"
    )

    parser.add_argument(
        "--sample",
        choices=["clear_run", "ambiguous_run"],
        help="Save this run in the corresponding samples folder.",
    )

    parser.add_argument(
        "--user",
        default="guest",
        help="User name for saved preferences (default: guest).",
    )

    args = parser.parse_args()

    print("\nJOVEO TALENT MARKET SCOUT AGENT")
    print("=" * 55)

    request = get_hiring_request(args.user)
    request_data = request.model_dump(mode="json")

    run_id = str(uuid.uuid4())

    if args.sample:
        output_dir = SAMPLES_DIR / args.sample
    else:
        output_dir = OUTPUTS_DIR / run_id

    if output_dir.exists() and any(output_dir.iterdir()):
        confirmation = input(
            f"\n{output_dir} already contains files. "
            "Overwrite them? (yes/no): "
        ).strip().lower()

        if confirmation not in ("yes", "y"):
            print("Run cancelled. Existing files were preserved.")
            return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = DATA_DIR / "checkpoints.sqlite"
    memory_path = DATA_DIR / "joveo_memory.sqlite"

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

    config = {"configurable": {"thread_id": run_id}}

    print("\nStarting LangGraph workflow...")
    print(f"Run ID: {run_id}")

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:

        memory_connection = sqlite3.connect(str(memory_path))

        try:
            memory_store = SqliteStore(memory_connection)
            memory_store.setup()
            memory_connection.commit()

            graph = build_graph(
                checkpointer=checkpointer,
                store=memory_store,
            )

            result = graph.invoke(initial_state, config=config)

            while result.get("__interrupt__"):
                interrupts = result["__interrupt__"]

                answers = collect_human_answers(interrupts)

                print("\nResuming graph with your answers...")

                result = graph.invoke(Command(resume=answers), config=config)

            save_hiring_memory(memory_store, request_data, run_id)
            save_user_preferences(memory_store, args.user, request_data)

            print("Persistent hiring memory saved.")

        finally:
            memory_connection.close()

    print("\nLangGraph workflow completed.")

    save_run_artifacts(
        result=result,
        request=request_data,
        run_id=run_id,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()