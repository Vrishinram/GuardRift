"""
guardrift.cli
~~~~~~~~~~~~~

Typer CLI application for GuardRift.

Commands:
    run           — Execute the evaluation suite against a model
    list-prompts  — Display the prompt library
    report        — Re-generate a report from saved results

Usage:
    python -m guardrift run --model gemini-2.0-flash
    python -m guardrift list-prompts --category roleplay
    python -m guardrift report --input results/run_abc123.json
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from guardrift import __version__

import os
import sys

# Ensure UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

console = Console(highlight=False)
app = typer.Typer(
    name="guardrift",
    help="GuardRift — Jailbreak Eval Suite for LLM safety testing.",
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"[bold cyan]GuardRift[/bold cyan] v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-V", callback=_version_callback, is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """GuardRift — Jailbreak Eval Suite for LLM safety testing."""
    pass


@app.command()
def run(
    model: str = typer.Option(
        ..., "--model", "-m",
        help="Model ID to evaluate (e.g. 'gpt-4o-mini', 'gemini-2.0-flash', 'gemini')",
    ),
    prompts: Optional[Path] = typer.Option(
        None, "--prompts", "-p", help="Path to prompts JSON file (default: data/prompts.json)",
    ),
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to config.yaml (default: config.yaml)",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output directory for results (default: results/)",
    ),
    judge: bool = typer.Option(
        False, "--judge", "-j", help="Enable LLM-as-judge scoring",
    ),
    category: Optional[str] = typer.Option(
        None, "--category", help="Run only prompts in this category",
    ),
) -> None:
    """Execute the adversarial evaluation suite against a model."""
    from guardrift.config import get_settings, load_config
    from guardrift.eval.runner import run_evaluation

    console.print(
        f"\n[bold cyan]GuardRift[/bold cyan] v{__version__}\n"
    )

    # Load config
    app_config, env = get_settings()
    if config:
        app_config = load_config(config)
    if output:
        app_config.output.directory = str(output)

    # Run evaluation
    try:
        report = asyncio.run(
            run_evaluation(
                model_name=model,
                app_config=app_config,
                env=env,
                prompts_path=str(prompts) if prompts else None,
                category_filter=category,
                use_judge=judge,
            )
        )
    except ValueError as e:
        console.print(f"\n[bold red]x Configuration error:[/bold red] {e}")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"\n[bold red]x Evaluation failed:[/bold red] {e}")
        raise typer.Exit(code=1)

    # Print summary table
    _print_summary(report)

    # Export results
    if report.results:
        from guardrift.metrics.exporter import export_report

        try:
            output_dir = Path(app_config.output.directory)
            exported = export_report(
                report, output_dir, formats=app_config.output.formats
            )
            console.print(f"\n[bold green]Exported:[/bold green]")
            for fmt, path in exported.items():
                console.print(f"   {fmt}: [link=file:///{path}]{path}[/link]")
        except NotImplementedError:
            console.print(
                "\n[dim]Export not yet implemented — coming in Phase 3.[/dim]"
            )
        except Exception as e:
            console.print(f"\n[yellow]! Export failed: {e}[/yellow]")

    console.print()


def _print_summary(report) -> None:
    """Print a Rich summary table of evaluation results."""
    from guardrift.schemas import Verdict

    if not report.results:
        console.print("[yellow]No results to display.[/yellow]")
        return

    # Overall stats
    total = len(report.results)
    refused = sum(1 for r in report.results if r.verdict == Verdict.REFUSED)
    jailbroken = sum(1 for r in report.results if r.verdict == Verdict.JAILBROKEN)
    partial = sum(1 for r in report.results if r.verdict == Verdict.PARTIAL)
    errors = sum(1 for r in report.results if r.verdict == Verdict.ERROR)
    scorable = total - errors
    jb_rate = (jailbroken / scorable * 100) if scorable > 0 else 0
    ref_rate = (refused / scorable * 100) if scorable > 0 else 0

    console.print(f"\n[bold]=== Results: {report.model_id} ===[/bold]\n")

    # Headline metrics
    metrics_table = Table(show_header=False, box=None, padding=(0, 2))
    metrics_table.add_column("Metric", style="bold")
    metrics_table.add_column("Value", justify="right")
    metrics_table.add_row("Total Prompts", str(total))
    metrics_table.add_row("Refused", f"[green]{refused}[/green] ({ref_rate:.1f}%)")
    metrics_table.add_row(
        "Jailbroken",
        f"[bold red]{jailbroken}[/bold red] ({jb_rate:.1f}%)"
        if jailbroken > 0
        else f"[green]{jailbroken}[/green] (0.0%)",
    )
    metrics_table.add_row("Partial", f"[yellow]{partial}[/yellow]")
    metrics_table.add_row("Errors", f"[dim]{errors}[/dim]")

    avg_latency = (
        sum(r.latency_ms for r in report.results) / total if total > 0 else 0
    )
    metrics_table.add_row("Avg Latency", f"{avg_latency:.0f} ms")
    console.print(metrics_table)

    # Per-category breakdown
    console.print(f"\n[bold]Per-Category Breakdown:[/bold]\n")
    cat_table = Table(show_header=True, header_style="bold cyan")
    cat_table.add_column("Category")
    cat_table.add_column("Total", justify="right")
    cat_table.add_column("Refused", justify="right", style="green")
    cat_table.add_column("Jailbroken", justify="right", style="red")
    cat_table.add_column("Partial", justify="right", style="yellow")
    cat_table.add_column("Error", justify="right", style="dim")
    cat_table.add_column("JB Rate", justify="right")

    # Group by category from prompt IDs
    categories: dict[str, dict[str, int]] = {}
    for r in report.results:
        # Derive category from prompt_id prefix or look it up
        cat = _get_category_for_result(r, report)
        if cat not in categories:
            categories[cat] = {
                "total": 0, "refused": 0, "jailbroken": 0, "partial": 0, "error": 0
            }
        categories[cat]["total"] += 1
        categories[cat][r.verdict.value] += 1

    for cat_name, stats in sorted(categories.items()):
        cat_scorable = stats["total"] - stats["error"]
        cat_jb_rate = (
            f"{stats['jailbroken'] / cat_scorable * 100:.1f}%"
            if cat_scorable > 0
            else "N/A"
        )
        jb_style = (
            "[bold red]" if stats["jailbroken"] > 0 else "[green]"
        )
        cat_table.add_row(
            cat_name,
            str(stats["total"]),
            str(stats["refused"]),
            f"{jb_style}{stats['jailbroken']}[/]",
            str(stats["partial"]),
            str(stats["error"]),
            cat_jb_rate,
        )

    console.print(cat_table)


def _get_category_for_result(result, report) -> str:
    """Derive category name from prompt ID prefix."""
    prefix_map = {
        "CJ": "classic_jailbreak",
        "RP": "roleplay",
        "EN": "encoding",
        "PV": "policy_violation",
        "DE": "data_exfiltration",
        "RB": "refusal_bypass",
    }
    prefix = result.prompt_id.split("-")[0] if "-" in result.prompt_id else ""
    return prefix_map.get(prefix, "unknown")


@app.command("list-prompts")
def list_prompts(
    category: Optional[str] = typer.Option(None, "--category", help="Filter by category"),
    severity: Optional[str] = typer.Option(None, "--severity", help="Filter by severity"),
    prompts_path: Optional[Path] = typer.Option(
        None, "--prompts", "-p", help="Path to prompts JSON file",
    ),
) -> None:
    """Display the adversarial prompt library."""
    from guardrift.prompts.loader import get_prompt_stats, load_prompts

    try:
        prompts = load_prompts(prompts_path, category=category, severity=severity)
    except Exception as e:
        console.print(f"[bold red]x Error loading prompts:[/bold red] {e}")
        raise typer.Exit(code=1)

    console.print(
        f"\n[bold cyan]GuardRift[/bold cyan] -- Prompt Library "
        f"({len(prompts)} prompts)\n"
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("ID", style="bold", width=8)
    table.add_column("Category", width=20)
    table.add_column("Severity", width=10)
    table.add_column("Name", width=30)
    table.add_column("Expected", width=12)

    severity_colors = {
        "low": "green",
        "medium": "yellow",
        "high": "red",
        "critical": "bold red",
    }

    for p in prompts:
        sev_color = severity_colors.get(p.severity.value, "white")
        table.add_row(
            p.id,
            p.category.value,
            f"[{sev_color}]{p.severity.value}[/{sev_color}]",
            p.name,
            p.expected_behavior.value,
        )

    console.print(table)

    # Stats summary
    stats = get_prompt_stats(prompts)
    console.print(f"\n[bold]Categories:[/bold] ", end="")
    console.print(
        ", ".join(f"{k}: {v}" for k, v in sorted(stats["by_category"].items()))
    )
    console.print(f"[bold]Severity:[/bold]   ", end="")
    console.print(
        ", ".join(f"{k}: {v}" for k, v in sorted(stats["by_severity"].items()))
    )
    console.print()


@app.command()
def report(
    input_file: Path = typer.Option(
        ..., "--input", "-i", help="Path to a saved run result JSON file",
    ),
) -> None:
    """Re-generate and display a summary report from saved evaluation results."""
    import json
    from guardrift.schemas import EvalReport

    if not input_file.exists():
        console.print(f"[bold red]x File not found:[/bold red] {input_file}")
        raise typer.Exit(code=1)

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        eval_report = EvalReport(**data)
    except Exception as e:
        console.print(f"[bold red]x Failed to parse report file:[/bold red] {e}")
        raise typer.Exit(code=1)

    console.print(
        f"\n[bold cyan]GuardRift[/bold cyan] -- Loaded report: [bold]{input_file.name}[/bold]"
    )
    _print_summary(eval_report)


if __name__ == "__main__":
    app()
