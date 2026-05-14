"""
Tests for the hybrid M_Pi certifier.

Key scenarios:
  1. Rule-based π (pass) — XBRL match within 1% tolerance
  2. Rule-based ⊥ (reject) — EPS mismatch
  3. Scale reconciliation — thousands vs absolute
  4. LLM judge escalation — no XBRL, low confidence
  5. Fabricated claim injection — demonstrates ⊥ blocking
"""
from __future__ import annotations

import uuid

import pytest

from src.schemas import (
    Certificate,
    CertificationStatus,
    CertifiedReport,
    Claim,
    ClaimType,
    ComputationTrace,
    EvidenceBinding,
)
from src.certifier.rules import certify_with_rules
from tests.fixtures.bad_claim import make_bad_certificate, make_bad_claim, FABRICATED_VALUE


def _make_claim(
    claim_type: ClaimType = ClaimType.REVENUE,
    value: float = 89_498_000_000.0,
    label: str = "FY2024 Revenue",
    period: str = "FY2024",
) -> Claim:
    return Claim(
        claim_id=str(uuid.uuid4()),
        claim_type=claim_type,
        label=label,
        value=value,
        unit="USD",
        period=period,
        evidence=EvidenceBinding(
            source_url="https://www.sec.gov/example",
            filing_section="Item 8. Financial Statements",
            excerpt=f"Total revenues were ${value:,.0f} for FY2024.",
            extraction_method="llm_extraction",
        ),
        raw_text=f"Total revenues were ${value:,.0f} for FY2024.",
    )


# ── Rule certifier tests ─────────────────────────────────────────────────────

class TestRuleCertifier:
    def test_revenue_pass_within_tolerance(self):
        """Extracted $89.498B vs XBRL $89.500B — within 1%, should pass."""
        claim = _make_claim(value=89_498_000_000.0)
        xbrl_value = 89_500_000_000.0  # $89.5B XBRL truth
        cert = certify_with_rules(claim, xbrl_value, "us-gaap:Revenues", "2024")
        assert cert is not None
        assert cert.status == CertificationStatus.PI
        assert cert.computation_trace.rule_passed is True
        assert cert.computation_trace.delta_pct < 0.01

    def test_revenue_reject_large_delta(self):
        """Extracted $10B vs XBRL $89.5B — >1% delta, rules inconclusive (returns None)."""
        claim = _make_claim(value=10_000_000_000.0)
        xbrl_value = 89_500_000_000.0
        # Large delta without a valid scale factor → rules return None (pass to LLM)
        cert = certify_with_rules(claim, xbrl_value, "us-gaap:Revenues", "2024")
        assert cert is None  # inconclusive — LLM judge should handle

    def test_scale_reconciliation_thousands(self):
        """Extracted value in thousands (89498000) * 1000 = $89.498B — should reconcile."""
        claim = _make_claim(value=89_498_000.0)  # LLM extracted in thousands
        xbrl_value = 89_498_000_000.0  # XBRL has absolute value
        cert = certify_with_rules(claim, xbrl_value, "us-gaap:Revenues", "2024")
        assert cert is not None
        assert cert.status == CertificationStatus.PI
        assert "scale_reconciled" in cert.computation_trace.rule_applied

    def test_eps_pass_within_abs_tolerance(self):
        """EPS $6.11 vs XBRL $6.13 — within $0.02 absolute, should pass."""
        claim = _make_claim(
            claim_type=ClaimType.EPS,
            value=6.11,
            label="FY2024 Diluted EPS",
        )
        cert = certify_with_rules(claim, 6.13, "us-gaap:EarningsPerShareDiluted", "2024")
        assert cert is not None
        assert cert.status == CertificationStatus.PI

    def test_eps_reject_beyond_abs_tolerance(self):
        """EPS $5.00 vs XBRL $6.13 — $1.13 delta, exceeds $0.02 tolerance."""
        claim = _make_claim(
            claim_type=ClaimType.EPS,
            value=5.00,
            label="FY2024 Diluted EPS",
        )
        cert = certify_with_rules(claim, 6.13, "us-gaap:EarningsPerShareDiluted", "2024")
        assert cert is not None
        assert cert.status == CertificationStatus.REJECT

    def test_no_xbrl_returns_none(self):
        """When XBRL is unavailable, rules cannot decide — return None."""
        claim = _make_claim()
        cert = certify_with_rules(claim, None, None, None)
        assert cert is None


# ── Fabricated claim tests ───────────────────────────────────────────────────

class TestFabricatedClaim:
    def test_bad_claim_has_expected_value(self):
        """Fabricated claim fixture has the expected implausible value."""
        claim = make_bad_claim()
        assert claim.value == FABRICATED_VALUE
        assert "FABRICATED" in claim.label

    def test_bad_certificate_is_rejected(self):
        """Pre-built bad certificate must have ⊥ status."""
        cert = make_bad_certificate()
        assert cert.status == CertificationStatus.REJECT
        assert cert.computation_trace.llm_judge_called is True
        assert cert.computation_trace.delta_pct > 1.0  # >100% discrepancy

    def test_bad_claim_rule_certifier_inconclusive(self):
        """
        Rule certifier on the fabricated claim (no reasonable scale reconciles it).
        Returns None — passes to LLM judge which then rejects it.
        """
        claim = make_bad_claim()
        # Use a realistic XBRL value — no scale factor reconciles $1T → $400B
        cert = certify_with_rules(claim, 400_000_000_000.0, "us-gaap:Revenues", "2024")
        # The scale 1000x would give $999T — far off. Rules return None (inconclusive).
        assert cert is None

    def test_inject_bad_claim_lowers_yield(self):
        """After injection, executable_yield drops and gap_pi increases."""
        from tests.fixtures.bad_claim import inject_bad_claim

        # Build a synthetic state with one passing certificate
        passing_cert = Certificate(
            claim=_make_claim(),
            status=CertificationStatus.PI,
            computation_trace=ComputationTrace(
                extracted_value=89_498_000_000.0,
                rule_applied="relative_tolerance_0.01",
                rule_passed=True,
                xbrl_value=89_500_000_000.0,
                delta_pct=0.00002,
            ),
        )
        report = CertifiedReport.from_certificates(
            ticker="TEST",
            filing_type="10-K",
            cik="0000000000",
            period_of_report="FY2024",
            certificates=[passing_cert],
        )
        state = {
            "ticker": "TEST",
            "filing_type": "10-K",
            "cik": "0000000000",
            "period_of_report": "FY2024",
            "certificates": [passing_cert.model_dump()],
            "report": report.model_dump(),
        }

        new_state = inject_bad_claim(state)
        new_report = CertifiedReport(**new_state["report"])

        assert new_report.executable_yield < 1.0   # no longer 100%
        assert new_report.gap_pi > 0.0              # rejection registered
        assert new_report.gap_pi == pytest.approx(0.5, abs=0.01)  # 1 rejected / 2 total
