"""
Rule-based certifier — first stage of the hybrid M_Pi.

Rules are evaluated in priority order. The first matching rule determines
whether the claim passes (π) or fails (⊥). If no rule is conclusive,
the certifier returns None to signal fallthrough to the LLM judge.

Tolerance design:
  - 1% relative tolerance for XBRL-backed numeric claims
  - Exact match required for EPS (rounded to 2 decimal places)
  - Sign check: net income may be negative
"""
from __future__ import annotations

from src.schemas import (
    Claim,
    Certificate,
    CertificationStatus,
    ComputationTrace,
)

NUMERIC_TOLERANCE_PCT = 0.01    # 1% relative tolerance for revenue/income etc.
EPS_TOLERANCE_ABS = 0.02        # $0.02 absolute tolerance for EPS


def _relative_delta(extracted: float, reference: float) -> float | None:
    if reference == 0:
        return None
    return abs((extracted - reference) / reference)


def certify_with_rules(
    claim: Claim,
    xbrl_value: float | None,
    xbrl_concept: str | None,
    xbrl_period: str | None,
) -> Certificate | None:
    """
    Apply rule-based checks.

    Returns a Certificate if the rules are conclusive, None if the LLM judge
    should be consulted.
    """
    extracted = claim.value
    ctype = claim.claim_type.value

    # Rule 0: No XBRL ground truth available — cannot rule, pass to LLM
    if xbrl_value is None:
        return None

    trace_base = ComputationTrace(
        xbrl_value=xbrl_value,
        extracted_value=extracted,
    )

    # Rule 1: EPS — use absolute tolerance (small numbers, rounding matters)
    if ctype == "eps":
        delta_abs = abs(extracted - xbrl_value)
        trace = trace_base.model_copy(
            update={
                "rule_applied": f"eps_absolute_tolerance_{EPS_TOLERANCE_ABS}",
                "delta_pct": delta_abs / abs(xbrl_value) if xbrl_value != 0 else None,
            }
        )
        if delta_abs <= EPS_TOLERANCE_ABS:
            trace = trace.model_copy(update={"rule_passed": True})
            return Certificate(
                claim=claim,
                status=CertificationStatus.PI,
                computation_trace=trace,
            )
        else:
            trace = trace.model_copy(update={"rule_passed": False})
            return Certificate(
                claim=claim,
                status=CertificationStatus.REJECT,
                computation_trace=trace,
                escalation_reason=f"EPS mismatch: extracted={extracted}, xbrl={xbrl_value}, delta={delta_abs:.4f}",
            )

    # Rule 2: Standard numeric — 1% relative tolerance
    delta_pct = _relative_delta(extracted, xbrl_value)
    if delta_pct is not None:
        trace = trace_base.model_copy(
            update={
                "rule_applied": f"relative_tolerance_{NUMERIC_TOLERANCE_PCT}",
                "delta_pct": delta_pct,
            }
        )
        if delta_pct <= NUMERIC_TOLERANCE_PCT:
            trace = trace.model_copy(update={"rule_passed": True})
            return Certificate(
                claim=claim,
                status=CertificationStatus.PI,
                computation_trace=trace,
            )
        else:
            # Large delta — could be units mismatch (thousands vs millions)
            # Try scale reconciliation before hard rejection
            for scale in (1_000, 1_000_000, 1_000_000_000):
                scaled = extracted * scale
                delta_scaled = _relative_delta(scaled, xbrl_value)
                if delta_scaled is not None and delta_scaled <= NUMERIC_TOLERANCE_PCT:
                    trace = trace.model_copy(
                        update={
                            "rule_applied": f"scale_reconciled_{scale}x",
                            "rule_passed": True,
                            "delta_pct": delta_scaled,
                        }
                    )
                    return Certificate(
                        claim=claim,
                        status=CertificationStatus.PI,
                        computation_trace=trace,
                    )
            # Genuine mismatch — let LLM judge decide (don't hard-reject)
            return None

    # Rule 3: Zero-denominator (xbrl_value == 0) — pass to LLM judge
    return None
