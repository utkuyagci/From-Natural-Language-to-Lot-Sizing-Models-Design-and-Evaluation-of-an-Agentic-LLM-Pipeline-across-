"""
Lot Sizing Agent CLI.

Commands:
  solve  "problem description"   — solve a single problem (handles clarification interactively)
  chat                           — interactive REPL mode
  benchmark                      — run the full 90-problem benchmark

Usage:
  # After installing: lot-sizing-agent solve "..."
  # Or directly:      python -m lot_sizing_agent.cli solve "..."
  #                   uv run python -m lot_sizing_agent.cli chat
"""
from __future__ import annotations

from typing import Optional

import typer

app = typer.Typer(
    name="lot-sizing-agent",
    help="Multi-agent lot sizing optimization pipeline (LangGraph + Claude).",
    add_completion=False,
)


def _get_graph():
    from langgraph.checkpoint.memory import MemorySaver
    from .graph.pipeline import build_graph
    return build_graph(checkpointer=MemorySaver())


def _run_pipeline(
    question: str,
    known_optimal: Optional[float] = None,
) -> str:
    """
    Run the pipeline for a single question, handling clarification interrupts.
    Wrapped with @observe so every run appears as a named trace in Langfuse.
    """
    from .observability.langfuse_client import is_enabled, log_solution_scores

    if is_enabled():
        from langfuse import observe
        return observe(name="lot-sizing-pipeline", as_type="agent")(
            _run_pipeline_inner
        )(question, known_optimal)
    return _run_pipeline_inner(question, known_optimal)


def _run_pipeline_inner(
    question: str,
    known_optimal: Optional[float] = None,
) -> str:
    """Core pipeline runner — called directly or inside an @observe context."""
    from langgraph.types import Command
    from .graph.pipeline import make_initial_state
    from .observability.langfuse_client import get_langfuse_handler, log_solution_scores
    import uuid

    graph = _get_graph()
    thread_id = str(uuid.uuid4())

    callbacks = []
    handler = get_langfuse_handler()
    if handler:
        callbacks.append(handler)

    run_config: dict = {"configurable": {"thread_id": thread_id}}
    if callbacks:
        run_config["callbacks"] = callbacks

    initial_state = make_initial_state(user_input=question, known_optimal=known_optimal)
    current_input = initial_state
    final_state = None

    while True:
        last_state = None
        for chunk in graph.stream(current_input, config=run_config, stream_mode="values"):
            last_state = chunk

        graph_state = graph.get_state(run_config)
        interrupts = getattr(graph_state, "interrupts", None) or []

        if interrupts:
            interrupt_value = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            questions_text = (
                interrupt_value.get("questions", str(interrupt_value))
                if isinstance(interrupt_value, dict)
                else str(interrupt_value)
            )
            typer.echo("\n--- Clarification needed ---")
            typer.echo(questions_text)
            typer.echo("")
            user_answer = typer.prompt("Your answer")
            current_input = Command(resume=user_answer)
        else:
            final_state = last_state
            break

    if final_state is None:
        return "Pipeline did not produce a result."

    log_solution_scores(final_state)

    return final_state.get("final_answer") or final_state.get("error") or "No answer produced."


@app.command()
def solve(
    question: str = typer.Argument(..., help="Natural-language lot sizing problem description."),
    known_optimal: Optional[float] = typer.Option(None, "--known-optimal", "-k", help="Known optimal value for gap validation."),
):
    """Solve a single lot sizing problem from the command line."""
    typer.echo(f"\nSolving: {question[:80]}{'...' if len(question) > 80 else ''}\n")
    try:
        typer.echo(_run_pipeline(question, known_optimal=known_optimal))
    except KeyboardInterrupt:
        typer.echo("\nAborted.")
        raise typer.Exit(0)
    except Exception as e:
        typer.echo(f"\nError: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def chat():
    """Interactive REPL — type a problem, press Enter twice to submit."""
    typer.echo("=== Lot Sizing Agent — Interactive Mode ===")
    typer.echo("Describe your lot sizing problem and press Enter twice to submit.")
    typer.echo("Type 'exit' or 'quit' to stop.\n")

    while True:
        lines: list[str] = []
        typer.echo("Problem> ", nl=False)
        try:
            while True:
                line = input()
                if line.strip().lower() in ("exit", "quit"):
                    typer.echo("Goodbye!")
                    raise typer.Exit(0)
                if line == "" and lines:
                    break
                lines.append(line)
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nGoodbye!")
            raise typer.Exit(0)

        question = "\n".join(lines).strip()
        if not question:
            continue

        typer.echo()
        try:
            typer.echo(_run_pipeline(question))
        except Exception as e:
            typer.echo(f"Error: {e}", err=True)
        typer.echo()


@app.command()
def benchmark(
    limit: Optional[int] = typer.Option(None, "--limit", "-n", help="Limit to first N problems."),
    problems: str = typer.Option(
        "synthetic",
        "--problems", "-p",
        help="Which dataset: 'synthetic', 'real', 'all'.",
    ),
    dataset: Optional[str] = typer.Option(None, "--dataset", "-d", help="Override dataset path directly."),
    category: Optional[list[str]] = typer.Option(
        None, "--category", "-c",
        help="Restrict to a category, repeatable: single-item-uncapacitated, "
             "single-item-capacitated, multi-item, multi-level, small-bucket, stochastic.",
    ),
    tier: Optional[list[int]] = typer.Option(
        None, "--tier", "-t", help="Restrict to a complexity tier (1-6), repeatable.",
    ),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Results JSON path (auto-generated under results/ if omitted)."),
    verbose: bool = typer.Option(True, "--verbose/--quiet"),
):
    """Run the full benchmark over the lot sizing dataset (agent only).

    Examples:
      lot-sizing-agent benchmark                          # all 90, agent only
      lot-sizing-agent benchmark -o results/my_run.json   # named output
      lot-sizing-agent benchmark --tier 1 --limit 3       # quick smoke test
    """
    from .evaluation.benchmark import run_benchmark

    valid = ("synthetic", "real", "all")
    if problems not in valid:
        typer.echo(f"Error: --problems must be one of: {', '.join(valid)} (got '{problems}')", err=True)
        raise typer.Exit(1)

    typer.echo(f"=== Running Lot Sizing Benchmark  [{problems}] ===\n")
    try:
        results = run_benchmark(
            limit=limit, problems=problems, dataset_path=dataset, verbose=verbose,
            categories=category, tiers=tier, output_path=output,
        )
        typer.echo(f"\nCompleted {len(results)} problems.")
    except KeyboardInterrupt:
        typer.echo("\nBenchmark interrupted.")
        raise typer.Exit(0)


@app.command()
def compare(
    limit: Optional[int] = typer.Option(None, "--limit", "-n", help="Limit to first N problems."),
    problems: str = typer.Option(
        "synthetic",
        "--problems", "-p",
        help="Which dataset to use: 'synthetic' (90 generated), 'real' (7 literature), 'all' (both).",
    ),
    dataset: Optional[str] = typer.Option(None, "--dataset", "-d", help="Override dataset path directly."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Full results JSON path (auto-generated if omitted)."),
    category: Optional[list[str]] = typer.Option(
        None, "--category", "-c",
        help="Restrict to a category, repeatable: single-item-uncapacitated, "
             "single-item-capacitated, multi-item, multi-level, small-bucket, stochastic.",
    ),
    tier: Optional[list[int]] = typer.Option(
        None, "--tier", "-t", help="Restrict to a complexity tier (1-6), repeatable.",
    ),
    verbose: bool = typer.Option(True, "--verbose/--quiet"),
):
    """Compare agent pipeline vs. single LLM on the benchmark dataset.

    Examples:
      lot-sizing-agent compare                        # all 90 synthetic problems
      lot-sizing-agent compare --problems real        # 7 real literature problems
      lot-sizing-agent compare --problems all         # 97 problems combined
      lot-sizing-agent compare --limit 5              # first 5 (easiest) problems
      lot-sizing-agent compare --category multi-level # one category only
      lot-sizing-agent compare --tier 1 --tier 2      # the two single-item tiers
    """
    from .evaluation.benchmark import run_comparison

    valid = ("synthetic", "real", "all")
    if problems not in valid:
        typer.echo(f"Error: --problems must be one of: {', '.join(valid)} (got '{problems}')", err=True)
        raise typer.Exit(1)

    typer.echo(f"=== Agent vs. LLM Comparison  [{problems} problems] ===\n")
    try:
        run_comparison(
            limit=limit,
            dataset_path=dataset,
            problems=problems,
            output_path=output,
            verbose=verbose,
            categories=category,
            tiers=tier,
        )
    except KeyboardInterrupt:
        typer.echo("\nComparison interrupted.")
        raise typer.Exit(0)


def main():
    app()


if __name__ == "__main__":
    main()
