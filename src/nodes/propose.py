"""
Propose node — MG (claim generator).

Uses claude-sonnet-4-6 with adaptive thinking to extract financial claims
from the SEC filing text. Each claim includes a verbatim evidence excerpt
and structured metadata for downstream certification.

Output: list[Claim] written to AgentState.proposed_claims
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

import anthropic

from src.schemas import (
    AgentState,
    Claim,
    ClaimType,
    EvidenceBinding,
)

PROPOSE_MODEL = "claude-sonnet-4-6"

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    return _client


PROPOSE_SYSTEM = """\
You are a financial analyst extracting claims from SEC filings for a Permissibility Machine.

For each financial claim you find, output a JSON object with exactly this structure:
{
  "claim_type": <one of: revenue|net_income|eps|operating_cash_flow|capex|rd_expense|segment_revenue|guidance>,
  "label": "<human-readable label, e.g. 'FY2024 Revenue'>",
  "value": <numeric value as a float, always in absolute USD (not thousands) or USD/share for EPS>,
  "unit": "<'USD' or 'USD/share'>",
  "period": "<fiscal period, e.g. 'FY2024' or 'Q3 2024'>",
  "filing_section": "<section name, e.g. 'Item 8. Financial Statements'>",
  "excerpt": "<verbatim sentence(s) from the filing that state this number>",
  "raw_text": "<the single sentence that best asserts this claim>"
}

Return a JSON array of these objects. Extract ALL of:
- Total revenue / net sales for the fiscal year or latest quarter
- Net income / net loss
- Diluted EPS
- Operating cash flow
- Capital expenditures (CapEx)
- R&D expense (if mentioned)
- Segment revenue breakdown (if provided)
- Forward guidance ranges (if provided — use the midpoint as value)

Rules:
1. ONLY include claims explicitly stated with a numeric value in the filing.
2. Convert all values to absolute USD (e.g., "$89.5 billion" → 89500000000).
3. If a value appears in thousands, multiply by 1000; millions → 1000000; billions → 1000000000.
4. The excerpt must be a verbatim quote from the filing text.
5. Do not invent numbers. Do not hallucinate.
"""


def _parse_claims(raw_json: str, filing_url: str, cik: str) -> list[Claim]:
    cleaned = raw_json.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    items: list[dict[str, Any]] = json.loads(cleaned)
    claims: list[Claim] = []

    valid_types = {t.value for t in ClaimType}
    for item in items:
        ctype_raw = item.get("claim_type", "revenue")
        if ctype_raw not in valid_types:
            ctype_raw = "revenue"
        try:
            evidence = EvidenceBinding(
                source_url=filing_url,
                filing_section=item.get("filing_section", "Unknown section"),
                excerpt=item.get("excerpt", ""),
                extraction_method="llm_extraction",
            )
            claim = Claim(
                claim_id=str(uuid.uuid4()),
                claim_type=ClaimType(ctype_raw),
                label=item.get("label", ctype_raw),
                value=float(item.get("value", 0)),
                unit=item.get("unit", "USD"),
                period=item.get("period", "Unknown"),
                evidence=evidence,
                raw_text=item.get("raw_text", item.get("excerpt", "")),
            )
            claims.append(claim)
        except Exception:
            continue  # skip malformed individual claims

    return claims


def propose_node(state: dict) -> dict:
    """
    LangGraph node: propose financial claims from filing text.

    Synchronous wrapper — LangGraph expects sync nodes by default.
    We use streaming to get the full response, then parse it.
    """
    agent_state = AgentState(**state)

    if agent_state.error:
        return state

    if not agent_state.filing_text:
        return {**state, "error": "No filing text available for claim extraction"}

    client = _get_client()
    user_prompt = f"""Extract all financial claims from this {agent_state.filing_type} filing for {agent_state.ticker}.

Filing period: {agent_state.period_of_report}
Filing URL: {agent_state.filing_url}

--- FILING TEXT (truncated) ---
{agent_state.filing_text[:35_000]}
--- END FILING TEXT ---

Return a JSON array of claims. Include every numeric financial metric you find."""

    full_text = ""
    with client.messages.stream(
        model=PROPOSE_MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=PROPOSE_SYSTEM,
        messages=[{"role": "user", "content": user_prompt}],
    ) as stream:
        for text_chunk in stream.text_stream:
            full_text += text_chunk

    try:
        claims = _parse_claims(full_text, agent_state.filing_url or "", agent_state.cik or "")
    except (json.JSONDecodeError, Exception) as e:
        return {**state, "error": f"Failed to parse proposed claims: {e}\nRaw: {full_text[:500]}"}

    return {**state, "proposed_claims": [c.model_dump() for c in claims]}
