#!/usr/bin/env python3
"""
Real-Time Reasoning Engine — CLI Interface.

Beautiful Rich-based terminal UI that streams the reasoning process
in real time. Watch the engine decompose, search, reason, quantify
uncertainty, and synthesize — every step visible and auditable.

Usage:
    python cli.py "What are the geopolitical risks to AI chip supply chains?"
    python cli.py --provider openai "Your question here"
    python cli.py  # Interactive mode
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any, Optional

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from reasoning_engine.engine import ReasoningEngine
from reasoning_engine.models import (
    ConfidenceBadge,
    ConfidenceLevel,
    EvidencePackage,
    ReasoningDAG,
    ReasoningStep,
    ReasoningTrace,
    SynthesizedAnswer,
    UncertaintyAnalysis,
)

console = Console()

# ─── Color Scheme ────────────────────────────────────────────────────────────

STAGE_COLORS = {
    "decomposition": "cyan",
    "evidence": "yellow",
    "reasoning": "green",
    "uncertainty": "magenta",
    "synthesis": "bold blue",
}

CONFIDENCE_COLORS = {
    ConfidenceLevel.HIGH: "bold green",
    ConfidenceLevel.MEDIUM: "yellow",
    ConfidenceLevel.LOW: "bold red",
    ConfidenceLevel.UNCERTAIN: "dim red",
}

BADGE_STYLES = {
    ConfidenceBadge.VERIFIED: ("bold white on green", " VERIFIED "),
    ConfidenceBadge.LIKELY: ("bold white on blue", " LIKELY "),
    ConfidenceBadge.UNCERTAIN: ("bold white on yellow", " UNCERTAIN "),
    ConfidenceBadge.SPECULATIVE: ("bold white on red", " SPECULATIVE "),
}


# ─── Rich Callbacks ─────────────────────────────────────────────────────────


class RichCallbacks:
    """Renders engine events as beautiful Rich output in real time."""

    def __init__(self) -> None:
        self.current_stage: str = ""
        self._dag: Optional[ReasoningDAG] = None

    async def on_stage_start(self, stage: str, message: str) -> None:
        self.current_stage = stage
        color = STAGE_COLORS.get(stage, "white")
        stage_num = {
            "decomposition": "1/5",
            "evidence": "2/5",
            "reasoning": "3/5",
            "uncertainty": "4/5",
            "synthesis": "5/5",
        }.get(stage, "?/?")

        console.print()
        console.rule(
            f"[{color}]Stage {stage_num}: {stage.upper()}[/{color}]",
            style=color,
        )
        console.print(f"  [dim]{message}[/dim]")

    async def on_stage_complete(self, stage: str, result: Any) -> None:
        color = STAGE_COLORS.get(stage, "white")
        console.print(f"  [{color}]Stage complete.[/{color}]")

    async def on_decomposition(self, dag: ReasoningDAG) -> None:
        self._dag = dag
        tree = Tree(
            f"[bold cyan]Reasoning Plan[/bold cyan] — {len(dag.sub_questions)} sub-questions",
            guide_style="cyan",
        )

        sq_map = {sq.id: sq for sq in dag.sub_questions}
        for sq in dag.topological_order():
            type_badge = {
                "factual": "[green]FACTUAL[/green]",
                "analytical": "[yellow]ANALYTICAL[/yellow]",
                "speculative": "[red]SPECULATIVE[/red]",
            }.get(sq.type.value, sq.type.value)

            live_badge = " [bold magenta]LIVE DATA[/bold magenta]" if sq.requires_live_data else ""
            deps = ""
            if sq.dependencies:
                dep_texts = [sq_map[d].id for d in sq.dependencies if d in sq_map]
                deps = f" [dim](depends on: {', '.join(dep_texts)})[/dim]"

            tree.add(f"{type_badge}{live_badge} {sq.id}: {sq.text}{deps}")

        console.print(Panel(tree, border_style="cyan", padding=(1, 2)))

    async def on_evidence(self, sub_question_id: str, package: EvidencePackage) -> None:
        if package.search_failed:
            console.print(
                f"  [red]  {sub_question_id}: Search failed — {package.failure_reason}[/red]"
            )
            return

        if not package.evidences:
            console.print(
                f"  [dim]  {sub_question_id}: Using parametric knowledge (no live data needed)[/dim]"
            )
            return

        console.print(
            f"  [yellow]  {sub_question_id}: Found {len(package.evidences)} evidence(s) "
            f"from {len(package.search_queries)} queries[/yellow]"
        )
        for ev in package.evidences[:3]:
            confidence_color = CONFIDENCE_COLORS.get(ev.confidence, "white")
            console.print(
                f"    [{confidence_color}][{ev.confidence.value.upper()}][/{confidence_color}] "
                f"{ev.claim[:100]}{'...' if len(ev.claim) > 100 else ''}"
            )
            console.print(f"    [dim]  Source: {ev.source.title}[/dim]")

    async def on_reasoning_step(self, step: ReasoningStep) -> None:
        confidence_color = CONFIDENCE_COLORS.get(step.confidence, "white")

        panel_content = []
        panel_content.append(f"[bold]{step.sub_question_text}[/bold]\n")

        if step.known_facts:
            panel_content.append("[green]Known Facts:[/green]")
            for fact in step.known_facts:
                panel_content.append(f"  • {fact}")

        if step.supporting_evidence:
            panel_content.append("\n[yellow]Supporting Evidence:[/yellow]")
            for ev in step.supporting_evidence[:5]:
                panel_content.append(f"  • {ev[:120]}{'...' if len(ev) > 120 else ''}")

        if step.conflicts:
            panel_content.append("\n[red]Conflicts:[/red]")
            for conflict in step.conflicts:
                panel_content.append(f"  ⚠ {conflict}")

        if step.unverifiable:
            panel_content.append("\n[dim]Unverifiable:[/dim]")
            for item in step.unverifiable:
                panel_content.append(f"  ? {item}")

        panel_content.append(f"\n[bold]Reasoning:[/bold] {step.reasoning[:300]}")

        console.print(
            Panel(
                "\n".join(panel_content),
                title=f"[{confidence_color}]{step.sub_question_id} — Confidence: {step.confidence.value.upper()}[/{confidence_color}]",
                border_style=confidence_color.split()[-1],
                padding=(1, 2),
            )
        )

    async def on_uncertainty(self, analysis: UncertaintyAnalysis) -> None:
        badge_style, badge_text = BADGE_STYLES[analysis.confidence_badge]

        table = Table(show_header=True, header_style="bold magenta", expand=True)
        table.add_column("Metric", style="bold")
        table.add_column("Value")

        table.add_row(
            "Overall Confidence",
            f"{analysis.overall_confidence:.1%}",
        )
        table.add_row(
            "Confidence Badge",
            Text(badge_text, style=badge_style),
        )
        table.add_row(
            "Weakest Links",
            ", ".join(analysis.weakest_links) if analysis.weakest_links else "None",
        )

        console.print(Panel(table, title="[magenta]Uncertainty Analysis[/magenta]", border_style="magenta"))

        if analysis.flags:
            for flag in analysis.flags:
                icon = "🔬" if flag.type.value == "epistemic" else "🎲"
                console.print(
                    f"  {icon} [{flag.type.value.upper()}] {flag.message} "
                    f"[dim](severity: {flag.severity:.0%})[/dim]"
                )

    async def on_synthesis(self, answer: SynthesizedAnswer) -> None:
        pass  # Final answer is rendered separately

    async def on_error(self, stage: str, error: str) -> None:
        console.print(f"\n  [bold red]Error in {stage}: {error}[/bold red]")


def render_final_answer(answer: SynthesizedAnswer) -> None:
    """Render the complete final answer with all audit information."""
    console.print()
    console.rule("[bold blue]FINAL ANSWER[/bold blue]", style="bold blue")
    console.print()

    # Confidence badge
    badge_style, badge_text = BADGE_STYLES[answer.confidence_badge]
    console.print(Text(badge_text, style=badge_style), justify="center")
    console.print()

    # Main answer
    console.print(
        Panel(
            Markdown(answer.answer_text),
            title="[bold]Answer[/bold]",
            border_style="blue",
            padding=(1, 2),
        )
    )

    # Citations
    if answer.citations:
        citation_table = Table(
            show_header=True,
            header_style="bold",
            expand=True,
            title="Sources",
        )
        citation_table.add_column("#", style="bold cyan", width=4)
        citation_table.add_column("Source", ratio=3)
        citation_table.add_column("Claim", ratio=5)

        for cite in answer.citations:
            citation_table.add_row(
                f"[{cite.index}]",
                f"[link={cite.source_url}]{cite.source_title}[/link]",
                cite.claim[:150] + ("..." if len(cite.claim) > 150 else ""),
            )

        console.print(citation_table)

    # Key uncertainties
    if answer.key_uncertainties:
        console.print()
        console.print("[bold magenta]Key Uncertainties:[/bold magenta]")
        for unc in answer.key_uncertainties:
            console.print(f"  • {unc}")

    # Performance metadata
    if answer.metadata:
        console.print()
        meta_parts = []
        if "total_time_seconds" in answer.metadata:
            meta_parts.append(f"Total: {answer.metadata['total_time_seconds']}s")
        if "provider" in answer.metadata:
            meta_parts.append(f"Provider: {answer.metadata['provider']}")
        if "model" in answer.metadata:
            meta_parts.append(f"Model: {answer.metadata['model']}")
        if "sub_questions_count" in answer.metadata:
            meta_parts.append(f"Sub-questions: {answer.metadata['sub_questions_count']}")
        if "evidence_count" in answer.metadata:
            meta_parts.append(f"Evidence items: {answer.metadata['evidence_count']}")

        console.print(f"[dim]{'  |  '.join(meta_parts)}[/dim]")

    console.print()


def render_header() -> None:
    """Render the engine header."""
    header = """
╦═╗┌─┐┌─┐┬  ╔╦╗┬┌┬┐┌─┐  ╦═╗┌─┐┌─┐┌─┐┌─┐┌┐┌┬┌┐┌┌─┐  ╔═╗┌┐┌┌─┐┬┌┐┌┌─┐
╠╦╝├┤ ├─┤│   ║ ││││├┤   ╠╦╝├┤ ├─┤└─┐│ ││││││││ ┬  ║╣ ││││ ┬││││├┤
╩╚═└─┘┴ ┴┴─┘ ╩ ┴┴ ┴└─┘  ╩╚═└─┘┴ ┴└─┘└─┘┘└┘┴┘└┘└─┘  ╚═╝┘└┘└─┘┴┘└┘└─┘
    """
    console.print(
        Panel(
            Text(header, style="bold cyan", justify="center"),
            subtitle="[dim]Transparent • Auditable • Observable[/dim]",
            border_style="cyan",
        )
    )


async def run_question(question: str, provider_name: str = "claude") -> SynthesizedAnswer:
    """Run a question through the engine with Rich output."""
    render_header()
    console.print()
    console.print(
        Panel(
            f"[bold]{question}[/bold]",
            title="[bold]Question[/bold]",
            border_style="white",
            padding=(1, 2),
        )
    )

    engine = ReasoningEngine(provider_name=provider_name)
    callbacks = RichCallbacks()

    with console.status("[bold cyan]Initializing reasoning engine...[/bold cyan]", spinner="dots"):
        await asyncio.sleep(0.1)  # Let the status render

    answer = await engine.reason(question, callbacks=callbacks)
    render_final_answer(answer)
    return answer


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Real-Time Reasoning Engine — Transparent AI Reasoning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py "What are the geopolitical risks to AI chip supply chains?"
  python cli.py --provider openai "Is scaling all you need for AGI?"
  python cli.py  # Interactive mode
        """,
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="The question to reason about",
    )
    parser.add_argument(
        "--provider",
        choices=["claude", "openai"],
        default="claude",
        help="LLM provider to use (default: claude)",
    )

    args = parser.parse_args()

    if args.question:
        question = args.question
    else:
        render_header()
        console.print()
        question = console.input("[bold cyan]Enter your question:[/bold cyan] ").strip()
        if not question:
            console.print("[red]No question provided. Exiting.[/red]")
            sys.exit(1)

    try:
        asyncio.run(run_question(question, provider_name=args.provider))
    except KeyboardInterrupt:
        console.print("\n[dim]Reasoning interrupted.[/dim]")
        sys.exit(0)
    except ValueError as e:
        console.print(f"\n[bold red]Configuration error:[/bold red] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("[dim]Set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env[/dim]")
        sys.exit(1)


if __name__ == "__main__":
    main()
