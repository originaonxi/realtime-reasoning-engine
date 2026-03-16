#!/usr/bin/env python3
"""
Real-Time Reasoning Engine — Demo Runner.

Showcases the engine on 5 carefully chosen questions that demonstrate
different reasoning capabilities:
  1. Live data + multi-step reasoning (geopolitics + supply chains)
  2. Analytical synthesis (comparing AI visions)
  3. Live research + uncertainty handling (scaling laws critique)
  4. Careful uncertainty flagging (comparing training approaches)
  5. Speculative reasoning with epistemic humility (existential risk)

Usage:
    python demo.py --all                  # Run all 5 demos
    python demo.py --question 1           # Run demo #1 only
    python demo.py --question 3 --provider openai  # Demo #3 with OpenAI
    python demo.py --list                 # List available demos
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cli import render_final_answer, render_header, RichCallbacks
from reasoning_engine.engine import ReasoningEngine

console = Console()

# ─── Demo Questions ──────────────────────────────────────────────────────────

DEMOS = [
    {
        "number": 1,
        "question": "What are the current geopolitical risks to AI chip supply chains?",
        "capability": "Live data + multi-step reasoning",
        "description": (
            "Tests the engine's ability to decompose a complex geopolitical question, "
            "fetch current data about TSMC, US-China relations, export controls, and "
            "synthesize a multi-factor risk analysis with proper uncertainty."
        ),
    },
    {
        "number": 2,
        "question": (
            "Is Sam Altman's vision for AGI fundamentally different from "
            "Demis Hassabis's approach?"
        ),
        "capability": "Analytical synthesis + comparison",
        "description": (
            "Tests analytical reasoning: requires understanding two different AI "
            "philosophies, finding specific claims from each leader, comparing them "
            "on multiple dimensions, and acknowledging uncertainty about private views."
        ),
    },
    {
        "number": 3,
        "question": (
            "What is the strongest current argument against scaling laws "
            "continuing to hold?"
        ),
        "capability": "Live research + uncertainty quantification",
        "description": (
            "Tests the engine's ability to find cutting-edge arguments, weigh "
            "evidence from multiple sources, and honestly quantify how uncertain "
            "the scaling laws debate really is."
        ),
    },
    {
        "number": 4,
        "question": (
            "How does Grok's training approach differ from Claude's based on "
            "what is publicly known?"
        ),
        "capability": "Careful uncertainty flagging",
        "description": (
            "Tests epistemic honesty: both companies reveal limited training details. "
            "The engine must distinguish confirmed facts from speculation, flag what "
            "isn't publicly known, and resist confabulating details."
        ),
    },
    {
        "number": 5,
        "question": "What would have to be true for AI to cause human extinction by 2040?",
        "capability": "Speculative reasoning + epistemic humility",
        "description": (
            "Tests the engine's ability to reason about speculative scenarios with "
            "intellectual rigor. Must identify concrete preconditions, flag inherent "
            "uncertainties, and distinguish epistemic from aleatoric uncertainty."
        ),
    },
]


def render_demo_header(demo: dict) -> None:
    """Render a demo introduction panel."""
    content = (
        f"[bold]Question:[/bold] {demo['question']}\n\n"
        f"[bold]Capability tested:[/bold] {demo['capability']}\n\n"
        f"[dim]{demo['description']}[/dim]"
    )
    console.print(
        Panel(
            content,
            title=f"[bold yellow]Demo #{demo['number']}[/bold yellow]",
            border_style="yellow",
            padding=(1, 2),
        )
    )


def list_demos() -> None:
    """List all available demo questions."""
    render_header()
    console.print()

    table = Table(
        title="Available Demo Questions",
        show_header=True,
        header_style="bold cyan",
        expand=True,
    )
    table.add_column("#", style="bold", width=4)
    table.add_column("Question", ratio=4)
    table.add_column("Capability", ratio=2)

    for demo in DEMOS:
        table.add_row(str(demo["number"]), demo["question"], demo["capability"])

    console.print(table)
    console.print()
    console.print("[dim]Run with: python demo.py --question N[/dim]")


async def run_demo(demo_number: int, provider_name: str = "claude") -> None:
    """Run a single demo question."""
    demo = next((d for d in DEMOS if d["number"] == demo_number), None)
    if not demo:
        console.print(f"[red]Demo #{demo_number} not found. Use --list to see available demos.[/red]")
        return

    render_header()
    console.print()
    render_demo_header(demo)
    console.print()

    engine = ReasoningEngine(provider_name=provider_name)
    callbacks = RichCallbacks()

    answer = await engine.reason(demo["question"], callbacks=callbacks)
    render_final_answer(answer)

    console.print(
        Panel(
            f"[green]Demo #{demo['number']} complete.[/green]\n"
            f"Capability demonstrated: {demo['capability']}",
            border_style="green",
        )
    )


async def run_all_demos(provider_name: str = "claude") -> None:
    """Run all 5 demo questions sequentially."""
    render_header()
    console.print()
    console.print(
        Panel(
            "[bold]Running all 5 demo questions[/bold]\n"
            "[dim]Each demonstrates a different reasoning capability.[/dim]",
            border_style="yellow",
            padding=(1, 2),
        )
    )

    for demo in DEMOS:
        console.print()
        console.rule(f"[bold yellow]Demo {demo['number']} of {len(DEMOS)}[/bold yellow]")
        console.print()
        render_demo_header(demo)
        console.print()

        engine = ReasoningEngine(provider_name=provider_name)
        callbacks = RichCallbacks()

        try:
            answer = await engine.reason(demo["question"], callbacks=callbacks)
            render_final_answer(answer)
        except Exception as e:
            console.print(f"[bold red]Demo #{demo['number']} failed: {e}[/bold red]")
            continue

        console.print(
            Panel(
                f"[green]Demo #{demo['number']} complete — {demo['capability']}[/green]",
                border_style="green",
            )
        )

    console.print()
    console.rule("[bold green]All demos complete[/bold green]")
    console.print()


def main() -> None:
    """Demo runner entry point."""
    parser = argparse.ArgumentParser(
        description="Real-Time Reasoning Engine — Demo Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--question",
        type=int,
        choices=[1, 2, 3, 4, 5],
        help="Run a specific demo question (1-5)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 5 demo questions",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available demo questions",
    )
    parser.add_argument(
        "--provider",
        choices=["claude", "openai"],
        default="claude",
        help="LLM provider to use (default: claude)",
    )

    args = parser.parse_args()

    if args.list:
        list_demos()
        return

    if not args.question and not args.all:
        list_demos()
        console.print()
        console.print("[yellow]Use --question N or --all to run demos.[/yellow]")
        return

    try:
        if args.all:
            asyncio.run(run_all_demos(provider_name=args.provider))
        elif args.question:
            asyncio.run(run_demo(args.question, provider_name=args.provider))
    except KeyboardInterrupt:
        console.print("\n[dim]Demo interrupted.[/dim]")
        sys.exit(0)
    except ValueError as e:
        console.print(f"\n[bold red]Configuration error:[/bold red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
