"""
CLI entry point for the financial harness agent.

Usage:
    python run.py --ticker AAPL --filing 10-K
    python run.py --ticker MSFT --filing 10-Q --output-json results.json
    python run.py --ticker NVDA --filing 10-K --demo-reject
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

app = typer.Typer(
    name="financial-agent",
    help="Financial report analysis agent — Propose → Certify → Execute",
    add_completion=False,
)
console = Console()


def _check_api_key() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        console.print("[bold red]Error:[/] ANTHROPIC_API_KEY environment variable is not set.")
        console.print("Set it with: [cyan]export ANTHROPIC_API_KEY=your-key[/]")
        raise typer.Exit(1)


def _print_report(state: dict) -> None:
    """Pretty-print the CertifiedReport to the terminal."""
    report_dict = state.get("report")
    if not report_dict:
        error = state.get("error", "Unknown error")
        console.print(Panel(f"[bold red]Pipeline failed:[/] {error}", title="Error"))
        return

    from src.schemas import CertifiedReport, CertificationStatus
    from src.nodes.execute import _build_markdown, _format_value

    report = CertifiedReport(**report_dict)

    # Header panel
    console.print(Panel(
        f"[bold]{report.ticker}[/] — {report.filing_type}\n"
        f"Period: {report.period_of_report} | CIK: {report.cik}\n\n"
        f"[green]ExecutableYield (yΠ):[/] {report.executable_yield:.1%}   "
        f"[red]GapΠ:[/] {report.gap_pi:.1%}   "
        f"[yellow]Escalated:[/] {report.escalated_count}",
        title="[bold blue]Certified Financial Report[/]",
    ))

    # Claims table
    table = Table(title="Certified Claims", show_header=True, header_style="bold cyan")
    table.add_column("Status", width=12)
    table.add_column("Label", min_width=25)
    table.add_column("Value", justify="right", min_width=15)
    table.add_column("Period", min_width=10)
    table.add_column("Via", min_width=10)

    status_styles = {
        CertificationStatus.PI: "green",
        CertificationStatus.REJECT: "red",
        CertificationStatus.ESCALATE: "yellow",
    }
    status_labels = {
        CertificationStatus.PI: "✓ π pass",
        CertificationStatus.REJECT: "✗ ⊥ reject",
        CertificationStatus.ESCALATE: "⚠ escalate",
    }

    for cert in report.certificates:
        style = status_styles[cert.status]
        label = status_labels[cert.status]
        certifier_path = "LLM judge" if cert.computation_trace.llm_judge_called else "rules"
        table.add_row(
            f"[{style}]{label}[/]",
            cert.claim.label,
            _format_value(cert.claim.value, cert.claim.unit),
            cert.claim.period,
            certifier_path,
            style=style if cert.status != CertificationStatus.PI else "",
        )

    console.print(table)

    # Show escalation reasons if any
    escalated = [c for c in report.certificates if c.status == CertificationStatus.ESCALATE]
    if escalated:
        console.print("\n[bold yellow]Escalated (requires human review):[/]")
        for cert in escalated:
            console.print(f"  • {cert.claim['label']}: {cert.escalation_reason}")


@app.command()
def analyze(
    ticker: Annotated[str, typer.Option("--ticker", "-t", help="Stock ticker symbol, e.g. AAPL")],
    filing: Annotated[str, typer.Option("--filing", "-f", help="Filing type: 10-K or 10-Q")] = "10-K",
    output_json: Annotated[Optional[Path], typer.Option("--output-json", "-o", help="Save full report to JSON file")] = None,
    output_md: Annotated[Optional[Path], typer.Option("--output-md", help="Save report as Markdown file")] = None,
    demo_reject: Annotated[bool, typer.Option("--demo-reject", help="Inject a fabricated claim to demonstrate ⊥ rejection")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show computation traces")] = False,
) -> None:
    """
    Analyze an SEC filing and certify all financial claims.

    Implements Prof. Yang's Permissibility Thinking: Propose → Certify → Execute.
    Every claim is certified before output. Fabricated values are blocked (⊥).
    """
    _check_api_key()

    filing_upper = filing.upper()
    if filing_upper not in ("10-K", "10-Q"):
        console.print(f"[red]Invalid filing type:[/] {filing}. Must be 10-K or 10-Q.")
        raise typer.Exit(1)

    console.print(f"\n[bold blue]Financial Harness Agent[/] — Permissibility Thinking Framework")
    console.print(f"Analyzing [bold]{ticker.upper()}[/] {filing_upper}…\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Fetching EDGAR filing…", total=None)

        from src.graph import run_pipeline
        state = run_pipeline(ticker, filing_upper)

        progress.update(task, description="Certifying claims…")

        if demo_reject and state.get("report"):
            from tests.fixtures.bad_claim import inject_bad_claim
            state = inject_bad_claim(state)
            progress.update(task, description="Injecting fabricated claim for ⊥ demo…")

    _print_report(state)

    if output_json and state.get("report"):
        output_json.write_text(
            json.dumps(state["report"], indent=2, default=str),
            encoding="utf-8",
        )
        console.print(f"\n[dim]JSON saved to {output_json}[/]")

    if output_md and state.get("report"):
        from src.schemas import CertifiedReport
        from src.nodes.execute import _build_markdown
        report = CertifiedReport(**state["report"])
        output_md.write_text(_build_markdown(report), encoding="utf-8")
        console.print(f"[dim]Markdown saved to {output_md}[/]")

    if verbose and state.get("certificates"):
        console.print("\n[bold]Computation Traces:[/]")
        for cert in state["certificates"]:
            console.print_json(json.dumps(cert.get("computation_trace", {}), default=str))

    # Exit code: 0 if any claims passed, 1 if pipeline failed, 2 if all rejected
    if state.get("error"):
        raise typer.Exit(1)
    report = state.get("report", {})
    if report and report.get("executable_yield", 0) == 0.0 and report.get("gap_pi", 0) > 0:
        console.print("\n[bold red]WARNING:[/] All claims were rejected (GapΠ = 100%). This filing may contain fabricated data.")
        raise typer.Exit(2)


if __name__ == "__main__":
    app()
