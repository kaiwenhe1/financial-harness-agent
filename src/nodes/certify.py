"""
Certify node — M_Pi (Permissibility Machine).

Implements the hybrid certification pipeline:
  1. Rule-based certifier (fast, deterministic)
  2. LLM judge (claude-haiku-4-5) — only when rules are inconclusive
  3. Escalation if LLM confidence < 0.70

Each proposed claim receives a Certificate with a full computation trace.
This is M(2) proof-carrying execution per Prof. Yang's framework.
"""
from __future__ import annotations

import asyncio

from src.certifier.rules import certify_with_rules
from src.certifier.llm_judge import certify_with_llm
from src.edgar import extract_xbrl_value
from src.schemas import (
    AgentState,
    Certificate,
    Claim,
    CertificationStatus,
    ComputationTrace,
)


async def _certify_single(
    claim: Claim,
    xbrl_facts: dict | None,
) -> Certificate:
    """Run the hybrid certifier on a single claim."""
    # Step 1: Look up XBRL ground truth
    xbrl_value, xbrl_concept, xbrl_period = None, None, None
    if xbrl_facts:
        xbrl_value, xbrl_concept, xbrl_period = extract_xbrl_value(
            xbrl_facts,
            claim.claim_type.value,
            claim.period,
        )

    # Step 2: Try rule-based certifier first
    cert = certify_with_rules(claim, xbrl_value, xbrl_concept, xbrl_period)
    if cert is not None:
        return cert

    # Step 3: Fall through to LLM judge
    cert = await certify_with_llm(claim, xbrl_value, xbrl_concept)
    return cert


async def _certify_all(claims: list[Claim], xbrl_facts: dict | None) -> list[Certificate]:
    """Certify all claims concurrently (bounded by asyncio gather)."""
    tasks = [_certify_single(c, xbrl_facts) for c in claims]
    return await asyncio.gather(*tasks)


def certify_node(state: dict) -> dict:
    """LangGraph node: certify all proposed claims."""
    agent_state = AgentState(**state)

    if agent_state.error:
        return state

    if not agent_state.proposed_claims:
        return {**state, "error": "No claims to certify — propose node produced no output"}

    claims = [Claim(**c) if isinstance(c, dict) else c for c in agent_state.proposed_claims]
    xbrl_facts = agent_state.xbrl_facts

    # Run async certification in a new event loop (LangGraph node is sync)
    certificates = asyncio.run(_certify_all(claims, xbrl_facts))

    return {**state, "certificates": [c.model_dump() for c in certificates]}
