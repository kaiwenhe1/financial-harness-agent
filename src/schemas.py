"""
Pydantic schemas for the financial harness agent.

Implements the Propose → Certify → Execute data model:
  - Claim: raw output from MG (proposer)
  - EvidenceBinding: source traceability for a claim
  - Certificate: M(2) proof-carrying execution record
  - CertifiedReport: final output with metrics yΠ and GapΠ
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


CERTIFIER_VERSION = "1.0.0"


class ClaimType(str, Enum):
    REVENUE = "revenue"
    NET_INCOME = "net_income"
    EPS = "eps"
    OCF = "operating_cash_flow"
    CAPEX = "capex"
    RD = "rd_expense"
    SEGMENT = "segment_revenue"
    GUIDANCE = "guidance"


class CertificationStatus(str, Enum):
    PI = "π"       # pass — permissible
    REJECT = "⊥"  # reject — not permissible
    ESCALATE = "escalate"  # uncertain — needs human review


class EvidenceBinding(BaseModel):
    source_url: str
    filing_section: str  # e.g., "Item 8. Financial Statements"
    page_ref: str | None = None
    excerpt: str  # verbatim text from filing
    extraction_method: Literal["xbrl", "llm_extraction"] = "xbrl"
    xbrl_concept: str | None = None  # e.g., "us-gaap:Revenues"
    xbrl_period: str | None = None  # e.g., "2024-Q4"


class Claim(BaseModel):
    claim_id: str = Field(..., description="Unique identifier for this claim")
    claim_type: ClaimType
    label: str = Field(..., description="Human-readable label, e.g. 'FY2024 Revenue'")
    value: float = Field(..., description="Extracted numeric value in USD (or ratio for EPS)")
    unit: str = Field(default="USD", description="USD, USD/share, etc.")
    period: str = Field(..., description="Fiscal period, e.g. 'FY2024' or 'Q3 2024'")
    evidence: EvidenceBinding
    raw_text: str = Field(..., description="Original sentence from filing that asserted this claim")


class ComputationTrace(BaseModel):
    rule_applied: str | None = None         # e.g., "tolerance_match_1pct"
    rule_passed: bool | None = None
    xbrl_value: float | None = None         # ground truth from XBRL
    extracted_value: float = Field(..., description="Value from LLM extraction")
    delta_pct: float | None = None          # abs((extracted - xbrl) / xbrl)
    llm_judge_called: bool = False
    llm_judge_reasoning: str | None = None
    llm_judge_confidence: float | None = None  # 0.0–1.0


class Certificate(BaseModel):
    """M(2) proof-carrying execution record per the Permissibility Machine spec."""
    claim: Claim
    status: CertificationStatus
    computation_trace: ComputationTrace
    certifier_version: str = CERTIFIER_VERSION
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    escalation_reason: str | None = None


class CertifiedReport(BaseModel):
    ticker: str
    filing_type: str           # "10-K" or "10-Q"
    cik: str
    period_of_report: str
    certificates: list[Certificate]
    executable_yield: float    # yΠ = certified(π) / total
    gap_pi: float              # GapΠ = rejected(⊥) / total
    escalated_count: int
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    @classmethod
    def from_certificates(
        cls,
        ticker: str,
        filing_type: str,
        cik: str,
        period_of_report: str,
        certificates: list[Certificate],
    ) -> "CertifiedReport":
        total = len(certificates)
        if total == 0:
            return cls(
                ticker=ticker,
                filing_type=filing_type,
                cik=cik,
                period_of_report=period_of_report,
                certificates=[],
                executable_yield=0.0,
                gap_pi=0.0,
                escalated_count=0,
            )
        passed = sum(1 for c in certificates if c.status == CertificationStatus.PI)
        rejected = sum(1 for c in certificates if c.status == CertificationStatus.REJECT)
        escalated = sum(1 for c in certificates if c.status == CertificationStatus.ESCALATE)
        return cls(
            ticker=ticker,
            filing_type=filing_type,
            cik=cik,
            period_of_report=period_of_report,
            certificates=certificates,
            executable_yield=passed / total,
            gap_pi=rejected / total,
            escalated_count=escalated,
        )


class AgentState(BaseModel):
    """LangGraph state threaded through all nodes."""
    ticker: str
    filing_type: str
    cik: str | None = None
    period_of_report: str | None = None
    filing_url: str | None = None
    xbrl_facts: dict | None = None     # raw EDGAR XBRL JSON
    filing_text: str | None = None     # truncated 10-K/10-Q text for LLM
    proposed_claims: list[Claim] = Field(default_factory=list)
    certificates: list[Certificate] = Field(default_factory=list)
    report: CertifiedReport | None = None
    error: str | None = None
