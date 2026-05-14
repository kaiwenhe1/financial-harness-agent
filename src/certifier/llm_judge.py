"""
LLM-as-judge certifier — second stage of the hybrid M_Pi.

Called only when rule-based certifier returns None (inconclusive).
Uses claude-haiku-4-5 for cost efficiency (this is high-volume verification).

The judge receives: claim, evidence excerpt, and optional XBRL context.
It returns: {status: π|⊥|escalate, confidence: 0-1, reasoning: str}

Escalation threshold: confidence < 0.70 triggers human escalation.
"""
from __future__ import annotations

import json
import os

import anthropic

from src.schemas import (
    Claim,
    Certificate,
    CertificationStatus,
    ComputationTrace,
)

JUDGE_MODEL = "claude-haiku-4-5"
ESCALATE_CONFIDENCE_THRESHOLD = 0.70

_client: anthropic.AsyncAnthropic | None = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    return _client


JUDGE_SYSTEM = """\
You are a financial claim certifier for a Permissibility Machine (M_Pi).
Your job is to verify whether a financial claim extracted from an SEC filing
is accurately supported by the provided evidence.

You MUST respond with a JSON object in exactly this schema:
{
  "status": "π" | "⊥" | "escalate",
  "confidence": <float 0.0 to 1.0>,
  "reasoning": "<one to three sentence explanation>"
}

Decision rules:
- "π"  (pass):    The claim value is consistent with the evidence. Minor rounding or
                  unit differences (thousands vs millions) are acceptable if reconcilable.
- "⊥"  (reject):  The claim value contradicts the evidence, or no supporting evidence exists.
- "escalate":     The evidence is ambiguous, the filing period is unclear, or you cannot
                  reach confidence ≥ 0.70 for either π or ⊥.

Be strict. A fabricated number not in the excerpt must be rejected (⊥).
"""


def _build_user_prompt(claim: Claim, xbrl_value: float | None) -> str:
    parts = [
        f"**Claim to verify**",
        f"  Label:  {claim.label}",
        f"  Value:  {claim.value:,.2f} {claim.unit}",
        f"  Period: {claim.period}",
        f"  Type:   {claim.claim_type.value}",
        "",
        f"**Filing evidence excerpt**",
        f"  Section: {claim.evidence.filing_section}",
        f"  Text: {claim.evidence.excerpt[:2000]}",
        "",
        f"**Raw sentence that asserted the claim**",
        f"  {claim.raw_text}",
    ]
    if xbrl_value is not None:
        parts += [
            "",
            f"**XBRL ground truth (authoritative)**",
            f"  XBRL value: {xbrl_value:,.2f} {claim.unit}",
            f"  Note: the extracted value differs from XBRL by more than 1%. "
            f"Determine if this is a unit mismatch, rounding, or a genuine error.",
        ]
    return "\n".join(parts)


async def certify_with_llm(
    claim: Claim,
    xbrl_value: float | None,
    xbrl_concept: str | None,
) -> Certificate:
    """
    Call the LLM judge and return a Certificate.

    Uses streaming to avoid timeouts on slow inference.
    """
    client = _get_client()
    user_prompt = _build_user_prompt(claim, xbrl_value)

    full_text = ""
    async with client.messages.stream(
        model=JUDGE_MODEL,
        max_tokens=512,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user_prompt}],
    ) as stream:
        async for text_chunk in stream.text_stream:
            full_text += text_chunk

    # Parse JSON from response — the model is instructed to return only JSON
    try:
        # Strip markdown code fences if present
        cleaned = full_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: escalate with parsing failure noted
        result = {
            "status": "escalate",
            "confidence": 0.0,
            "reasoning": f"LLM judge response was not valid JSON: {full_text[:200]}",
        }

    raw_status = result.get("status", "escalate")
    confidence = float(result.get("confidence", 0.0))
    reasoning = result.get("reasoning", "")

    # Map string to enum
    status_map = {"π": CertificationStatus.PI, "⊥": CertificationStatus.REJECT}
    status = status_map.get(raw_status, CertificationStatus.ESCALATE)

    # Escalate if confidence is below threshold regardless of stated status
    if status != CertificationStatus.ESCALATE and confidence < ESCALATE_CONFIDENCE_THRESHOLD:
        status = CertificationStatus.ESCALATE

    trace = ComputationTrace(
        xbrl_value=xbrl_value,
        extracted_value=claim.value,
        delta_pct=abs((claim.value - xbrl_value) / xbrl_value) if xbrl_value else None,
        llm_judge_called=True,
        llm_judge_reasoning=reasoning,
        llm_judge_confidence=confidence,
    )

    escalation_reason = None
    if status == CertificationStatus.ESCALATE:
        escalation_reason = f"LLM judge confidence {confidence:.2f} < {ESCALATE_CONFIDENCE_THRESHOLD}: {reasoning}"

    return Certificate(
        claim=claim,
        status=status,
        computation_trace=trace,
        escalation_reason=escalation_reason,
    )
