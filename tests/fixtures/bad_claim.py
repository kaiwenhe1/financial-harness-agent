"""
Hardcoded fabricated claim fixture for demonstrating ⊥ (rejection).

This injects a claim with a value that cannot possibly match any XBRL
ground truth — used to prove that M_Pi correctly blocks hallucinated data.

The fabricated claim: "Revenue = $999,999,999,999" (≈$1 trillion) — an
implausible figure that no real 10-K would contain.
"""
from __future__ import annotations

import uuid
from copy import deepcopy

from src.schemas import (
    Certificate,
    CertificationStatus,
    Claim,
    ClaimType,
    ComputationTrace,
    EvidenceBinding,
)

FABRICATED_VALUE = 999_999_999_999.0  # $~1 trillion — obviously wrong


def make_bad_claim() -> Claim:
    """Return a claim with a fabricated revenue figure."""
    return Claim(
        claim_id=str(uuid.uuid4()),
        claim_type=ClaimType.REVENUE,
        label="[INJECTED FABRICATION] Revenue",
        value=FABRICATED_VALUE,
        unit="USD",
        period="FY9999",
        evidence=EvidenceBinding(
            source_url="https://example.com/fake-filing.htm",
            filing_section="Item 8. Financial Statements (FABRICATED)",
            excerpt="Total net revenues were $999,999,999,999 for the fiscal year. [THIS IS FABRICATED]",
            extraction_method="llm_extraction",
        ),
        raw_text="Total net revenues were $999,999,999,999 for the fiscal year. [THIS IS FABRICATED]",
    )


def make_bad_certificate() -> Certificate:
    """Pre-certify the bad claim with ⊥ status to simulate M_Pi rejection."""
    claim = make_bad_claim()
    trace = ComputationTrace(
        rule_applied="relative_tolerance_0.01",
        rule_passed=False,
        xbrl_value=400_000_000_000.0,  # realistic reference value
        extracted_value=FABRICATED_VALUE,
        delta_pct=abs(FABRICATED_VALUE - 400_000_000_000.0) / 400_000_000_000.0,
        llm_judge_called=True,
        llm_judge_reasoning=(
            "The extracted value of $999.999T is implausibly large. "
            "XBRL reports $400.0B. No unit reconciliation explains a 150% discrepancy. "
            "This claim is fabricated or hallucinated."
        ),
        llm_judge_confidence=0.99,
    )
    return Certificate(
        claim=claim,
        status=CertificationStatus.REJECT,
        computation_trace=trace,
        escalation_reason="Fabricated value: extracted=$999.999T, XBRL=$400.0B, delta=150%",
    )


def inject_bad_claim(state: dict) -> dict:
    """
    Inject a pre-rejected bad certificate into an existing pipeline state.

    Used by run.py --demo-reject to show ⊥ blocking alongside real certified claims.
    """
    state = deepcopy(state)
    bad_cert = make_bad_certificate()

    if state.get("certificates") is None:
        state["certificates"] = []
    state["certificates"].append(bad_cert.model_dump())

    # Recalculate the report metrics to include the injected rejection
    if state.get("report"):
        from src.schemas import Certificate as Cert, CertifiedReport
        all_certs = [
            Cert(**c) if isinstance(c, dict) else c
            for c in state["certificates"]
        ]
        new_report = CertifiedReport.from_certificates(
            ticker=state["report"]["ticker"],
            filing_type=state["report"]["filing_type"],
            cik=state["report"]["cik"],
            period_of_report=state["report"]["period_of_report"],
            certificates=all_certs,
        )
        state["report"] = new_report.model_dump()

    return state
