from langgraph.graph import StateGraph, START, END

from agent.state import TalentScoutState
from agent.nodes import (
    clarification_assessment_node,
    clarification_router,
    human_clarification_node,
)
from agent.search_nodes import (
    create_search_plan_node,
    approve_search_plan_node,
    adzuna_search_node,
    search_sufficiency_router,
)
from agent.analysis_nodes import (
    calculate_market_metrics_node,
    generate_market_brief_node,
    prepare_analysis_batches_node,
    analyze_posting_batch,
    dispatch_analysis_batches,
)


def build_graph(checkpointer=None, store=None):
    builder = StateGraph(TalentScoutState)

    builder.add_node("assess_clarity", clarification_assessment_node)
    builder.add_node("human_clarification", human_clarification_node)
    builder.add_node("create_search_plan", create_search_plan_node)
    builder.add_node("approve_search_plan", approve_search_plan_node)
    builder.add_node("search_jobs", adzuna_search_node)
    builder.add_node("prepare_analysis_batches", prepare_analysis_batches_node)
    builder.add_node("analyze_posting_batch", analyze_posting_batch)
    builder.add_node("calculate_metrics", calculate_market_metrics_node)
    builder.add_node("generate_market_brief", generate_market_brief_node)

    builder.add_edge(START, "assess_clarity")

    # Routing decision 1: clarify or skip
    builder.add_conditional_edges(
        "assess_clarity",
        clarification_router,
        {
            "ask_human": "human_clarification",
            "skip_clarification": "create_search_plan",
        },
    )

    builder.add_edge("human_clarification", "create_search_plan")
    builder.add_edge("create_search_plan", "approve_search_plan")
    builder.add_edge("approve_search_plan", "search_jobs")

    # Routing decision 2: enough postings, or broaden and fetch again
    builder.add_conditional_edges(
        "search_jobs",
        search_sufficiency_router,
        {
            "sufficient": "prepare_analysis_batches",
            "retry": "search_jobs",
            "insufficient": "prepare_analysis_batches",
        },
    )

    # Over 200 postings: fan out with Send. Otherwise go straight to metrics.
    builder.add_conditional_edges(
        "prepare_analysis_batches",
        dispatch_analysis_batches,
        ["analyze_posting_batch", "calculate_metrics"],
    )

    # Merge: every batch flows into one metrics step
    builder.add_edge("analyze_posting_batch", "calculate_metrics")
    builder.add_edge("calculate_metrics", "generate_market_brief")
    builder.add_edge("generate_market_brief", END)

    return builder.compile(checkpointer=checkpointer, store=store)