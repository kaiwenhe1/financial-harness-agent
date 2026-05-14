"""
LangGraph StateGraph orchestration.

Pipeline: fetch_filing → propose_claims → certify_claims → execute_output

Each node receives and returns the full AgentState dict.
Error short-circuits to END via conditional edges.
"""
from __future__ import annotations

import asyncio
import os
from typing import Literal

from langgraph.graph import StateGraph, END

from src.edgar import fetch_xbrl_facts, fetch_latest_filing_text, resolve_cik
from src.nodes.propose import propose_node
from src.nodes.certify import certify_node
from src.nodes.execute import execute_node
from src.schemas import AgentState


# ── Fetch node (async, no LLM) ──────────────────────────────────────────────

def fetch_filing_node(state: dict) -> dict:
    """
    Resolve CIK, fetch XBRL facts and latest filing text.

    Runs async calls synchronously via asyncio.run — LangGraph nodes are sync.
    """
    agent_state = AgentState(**state)

    async def _fetch():
        cik = await resolve_cik(agent_state.ticker)
        xbrl_facts, filing_result = await asyncio.gather(
            fetch_xbrl_facts(cik),
            fetch_latest_filing_text(cik, agent_state.filing_type),
        )
        filing_text, period_of_report, filing_url = filing_result
        return cik, xbrl_facts, filing_text, period_of_report, filing_url

    try:
        cik, xbrl_facts, filing_text, period_of_report, filing_url = asyncio.run(_fetch())
    except Exception as e:
        return {**state, "error": f"EDGAR fetch failed: {e}"}

    return {
        **state,
        "cik": cik,
        "xbrl_facts": xbrl_facts,
        "filing_text": filing_text,
        "period_of_report": period_of_report,
        "filing_url": filing_url,
    }


# ── Conditional router ───────────────────────────────────────────────────────

def _should_continue(state: dict) -> Literal["continue", "end_error"]:
    if state.get("error"):
        return "end_error"
    return "continue"


# ── Graph builder ────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct and compile the financial harness LangGraph."""
    # Use dict as state type (AgentState validates at each node)
    graph = StateGraph(dict)

    graph.add_node("fetch_filing", fetch_filing_node)
    graph.add_node("propose_claims", propose_node)
    graph.add_node("certify_claims", certify_node)
    graph.add_node("execute_output", execute_node)

    graph.set_entry_point("fetch_filing")

    graph.add_conditional_edges(
        "fetch_filing",
        _should_continue,
        {"continue": "propose_claims", "end_error": END},
    )
    graph.add_conditional_edges(
        "propose_claims",
        _should_continue,
        {"continue": "certify_claims", "end_error": END},
    )
    graph.add_conditional_edges(
        "certify_claims",
        _should_continue,
        {"continue": "execute_output", "end_error": END},
    )
    graph.add_edge("execute_output", END)

    return graph.compile()


def run_pipeline(ticker: str, filing_type: str) -> dict:
    """Run the full Propose → Certify → Execute pipeline."""
    app = build_graph()
    initial_state = {
        "ticker": ticker.upper(),
        "filing_type": filing_type.upper(),
        "cik": None,
        "period_of_report": None,
        "filing_url": None,
        "xbrl_facts": None,
        "filing_text": None,
        "proposed_claims": [],
        "certificates": [],
        "report": None,
        "error": None,
    }
    final_state = app.invoke(initial_state)
    return final_state
