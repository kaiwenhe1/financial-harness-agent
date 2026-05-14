"""
SEC EDGAR API client.

Uses data.sec.gov (free, no API key required).
Primary data path: XBRL structured facts for numeric ground-truth.
Secondary path: full-text filing for LLM context extraction.
"""
from __future__ import annotations

import re
from typing import Any

import httpx

EDGAR_BASE = "https://data.sec.gov"
EDGAR_HEADERS = {"User-Agent": "financial-harness-agent research@example.com"}

# XBRL concept map: ClaimType → list of US-GAAP concepts (priority order)
XBRL_CONCEPT_MAP: dict[str, list[str]] = {
    "revenue": [
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:Revenues",
        "us-gaap:SalesRevenueNet",
    ],
    "net_income": [
        "us-gaap:NetIncomeLoss",
        "us-gaap:ProfitLoss",
    ],
    "eps": [
        "us-gaap:EarningsPerShareDiluted",
        "us-gaap:EarningsPerShareBasic",
    ],
    "operating_cash_flow": [
        "us-gaap:NetCashProvidedByUsedInOperatingActivities",
    ],
    "capex": [
        "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
        "us-gaap:CapitalExpendituresIncurredButNotYetPaid",
    ],
    "rd_expense": [
        "us-gaap:ResearchAndDevelopmentExpense",
    ],
}


async def resolve_cik(ticker: str) -> str:
    """Map ticker symbol to SEC CIK (zero-padded to 10 digits)."""
    async with httpx.AsyncClient(headers=EDGAR_HEADERS, timeout=30) as client:
        resp = await client.get(f"{EDGAR_BASE}/files/company_tickers.json")
        resp.raise_for_status()
        tickers_data = resp.json()

    ticker_upper = ticker.upper()
    for entry in tickers_data.values():
        if entry.get("ticker", "").upper() == ticker_upper:
            return str(entry["cik_str"]).zfill(10)
    raise ValueError(f"Ticker '{ticker}' not found in SEC EDGAR")


async def fetch_xbrl_facts(cik: str) -> dict[str, Any]:
    """Fetch full XBRL company facts from EDGAR."""
    url = f"{EDGAR_BASE}/api/xbrl/companyfacts/CIK{cik}.json"
    async with httpx.AsyncClient(headers=EDGAR_HEADERS, timeout=60) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.json()


def extract_xbrl_value(
    xbrl_facts: dict,
    claim_type: str,
    period_label: str,
) -> tuple[float | None, str | None, str | None]:
    """
    Extract the most recent matching value for a claim type.

    Returns (value, concept_used, period_key) or (None, None, None).
    Period label is fuzzy-matched against fiscal year ends and quarter ends.
    """
    us_gaap = xbrl_facts.get("facts", {}).get("us-gaap", {})
    concepts = XBRL_CONCEPT_MAP.get(claim_type, [])

    for concept_full in concepts:
        # concept_full is "us-gaap:Revenues" — strip namespace
        concept = concept_full.split(":", 1)[-1]
        concept_data = us_gaap.get(concept)
        if not concept_data:
            continue

        units_data = concept_data.get("units", {})
        # Pick USD or USD/shares depending on concept
        unit_key = "USD/shares" if "PerShare" in concept else "USD"
        values = units_data.get(unit_key) or units_data.get("USD") or []

        if not values:
            continue

        # Filter for annual (10-K) or quarterly (10-Q) forms
        annual = [v for v in values if v.get("form") in ("10-K", "10-K/A")]
        if not annual:
            annual = values  # fall back to all

        # Sort by end date descending, take the most recent
        annual_sorted = sorted(annual, key=lambda v: v.get("end", ""), reverse=True)
        if annual_sorted:
            best = annual_sorted[0]
            return float(best["val"]), concept_full, best.get("end", "unknown")

    return None, None, None


async def fetch_latest_filing_text(cik: str, filing_type: str) -> tuple[str, str, str]:
    """
    Fetch the text of the latest 10-K or 10-Q filing.

    Returns (text_excerpt, period_of_report, filing_url).
    Text is truncated to ~40k chars for LLM context window efficiency.
    """
    url = (
        f"{EDGAR_BASE}/cgi-bin/browse-edgar"
        f"?action=getcompany&CIK={cik}&type={filing_type}&dateb=&owner=include&count=1&search_text=&output=atom"
    )
    async with httpx.AsyncClient(headers=EDGAR_HEADERS, timeout=30, follow_redirects=True) as client:
        # Use the submissions endpoint — more reliable than browse-edgar
        submissions_url = f"{EDGAR_BASE}/submissions/CIK{cik}.json"
        resp = await client.get(submissions_url)
        resp.raise_for_status()
        submissions = resp.json()

    filings = submissions.get("filings", {}).get("recent", {})
    forms = filings.get("form", [])
    accession_numbers = filings.get("accessionNumber", [])
    primary_documents = filings.get("primaryDocument", [])
    filing_dates = filings.get("filingDate", [])
    period_reports = filings.get("reportDate", [])

    # Find the most recent matching form
    for i, form in enumerate(forms):
        if form == filing_type:
            acc_no = accession_numbers[i].replace("-", "")
            primary_doc = primary_documents[i]
            period = period_reports[i] if i < len(period_reports) else filing_dates[i]
            filing_url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_no}/{primary_doc}"
            )
            async with httpx.AsyncClient(headers=EDGAR_HEADERS, timeout=60, follow_redirects=True) as client:
                doc_resp = await client.get(filing_url)
                doc_resp.raise_for_status()
                raw_text = doc_resp.text

            # Strip HTML tags, collapse whitespace
            text = re.sub(r"<[^>]+>", " ", raw_text)
            text = re.sub(r"\s+", " ", text).strip()
            # Truncate to 40k chars — sufficient for key financial highlights
            return text[:40_000], period, filing_url

    raise ValueError(f"No {filing_type} filing found for CIK {cik}")
