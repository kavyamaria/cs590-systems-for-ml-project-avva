"""
CLI entrypoint for AVVA.

Run a single CVE:
    python scripts/run_avva.py --cve CVE-2023-40267

Run the full benchmark:
    python scripts/run_avva.py --benchmark data/benchmark.json

Options:
    --cve          CVE ID to verify (looks it up in --benchmark-file)
    --benchmark    Path to benchmark JSON to run all entries
    --benchmark-file  Benchmark file to use for --cve lookups (default: data/benchmark.json)
    --output       Directory for telemetry JSONL files (default: results/)
    --max-retries  Reflection loop budget (default: AVVA_MAX_RETRIES env var or 5)
    --csv          CSV path to write after the run (default: <output>/<output-name>.csv)
"""

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

load_dotenv()

console = Console()
app = typer.Typer(add_completion=False)

DEFAULT_BENCHMARK = Path(__file__).parent.parent / "data" / "benchmark.json"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _default_collect_server_metrics() -> bool:
    try:
        from scripts.server_metrics import should_collect_server_metrics
    except ModuleNotFoundError:
        from server_metrics import should_collect_server_metrics

    return should_collect_server_metrics(os.getenv("AVVA_BASE_URL", ""))


def load_entries(benchmark_path: Path) -> list[dict]:
    data = json.loads(benchmark_path.read_text())
    return data["entries"]


def find_entry(entries: list[dict], cve_id: str) -> dict:
    for e in entries:
        if e["id"].upper() == cve_id.upper():
            return e
    console.print(f"[red]Error:[/red] {cve_id} not found in benchmark.")
    console.print(f"Known IDs: {', '.join(e['id'] for e in entries)}")
    raise typer.Exit(code=1)


def _print_text_panel(title: str, text: str) -> None:
    console.print(Panel(text.strip() or "(empty)", title=title, expand=False))


def _print_code_panel(title: str, code: str) -> None:
    console.print(
        Panel(
            Syntax(code.strip() or "# empty", "python", word_wrap=True),
            title=title,
            expand=False,
        )
    )


def _print_verbose_update(node_name: str, node_update: dict) -> None:
    if "ttft_log" in node_update:
        console.print(f"    [dim]TTFT:[/dim] {node_update['ttft_log'][-1]:.4f}s")

    if node_name == "analyze":
        _print_text_panel("analysis", node_update.get("analysis", ""))
    elif node_name in {"generate_poc", "reflect"}:
        _print_code_panel(node_name, node_update.get("poc_script", ""))
    elif node_name == "execute":
        result = node_update.get("execution_result")
        if result is None:
            return
        if result.setup_error:
            _print_text_panel("setup_error", result.setup_error)
        if result.stdout:
            _print_text_panel("stdout", result.stdout)
        if result.stderr:
            _print_text_panel("stderr", result.stderr)
        if result.feedback_summary:
            _print_text_panel("feedback", result.feedback_summary)
        if result.introspection_info:
            _print_text_panel("introspection", result.introspection_info)
        if result.differential_error:
            _print_text_panel("differential", result.differential_error)
        if result.patched_result and result.patched_result.stdout:
            _print_text_panel("patched stdout", result.patched_result.stdout)
        if result.patched_result and result.patched_result.stderr:
            _print_text_panel("patched stderr", result.patched_result.stderr)
    elif node_name == "finalize":
        console.print(f"    [dim]Final state verdict:[/dim] {node_update.get('verdict')}")


def run_one(
    entry: dict,
    max_iterations: int,
    output_dir: Path,
    verbose: bool = False,
) -> dict:
    """Run the full agent on a single benchmark entry and return a result summary."""
    # Imports are local so the CLI starts fast even if deps are slow to import
    from avva.agent.graph import build_graph
    from avva.agent.state import initial_state
    from avva.llm.client import OpenAIClient
    from avva.telemetry import make_telemetry

    output_dir.mkdir(parents=True, exist_ok=True)

    with make_telemetry(entry["id"], output_dir) as telemetry:
        llm = OpenAIClient.from_env()
        graph = build_graph(llm, telemetry)
        state = initial_state(entry, max_iterations)

        telemetry.emit("run_start", cve_id=entry["id"], max_iterations=max_iterations)
        if verbose:
            console.print(f"  [dim]Telemetry:[/dim] {telemetry.path}")
        t_start = time.monotonic()

        # stream() yields {node_name: state_update} as each node completes,
        # letting us print live progress without polling.
        final_state = None
        try:
            for event in graph.stream(state):
                node_name = next(iter(event))
                node_update = event[node_name]

                if node_name == "execute":
                    result = node_update.get("execution_result")
                    if result:
                        attempt = node_update.get("iteration", "?")
                        total_attempts = max_iterations + 1
                        status = (
                            "[green]verified[/green]"
                            if result.succeeded
                            else "[yellow]diff rejected[/yellow]"
                            if result.poc_succeeded and result.differential_checked
                            else "[green]exit 0[/green]"
                            if result.exit_code == 0
                            else f"[red]exit {result.exit_code}[/red]"
                        )
                        console.print(
                            f"  [dim][execute][/dim] attempt {attempt}/{total_attempts} "
                            f"→ {status} ({result.execution_time_ms / 1000:.1f}s exec, "
                            f"{result.provisioning_time_ms / 1000:.1f}s provision, "
                            f"score {result.progress_score}/5, "
                            f"stage {result.failure_stage or 'done'})"
                        )
                        if result.feedback_summary and not result.succeeded:
                            console.print(
                                f"    [dim]feedback:[/dim] {result.feedback_summary}"
                            )
                        if result.differential_error:
                            console.print(
                                f"    [yellow]differential:[/yellow] "
                                f"{result.differential_error}"
                            )
                elif node_name == "finalize":
                    pass  # verdict printed below
                else:
                    console.print(f"  [dim][{node_name}][/dim]")

                if verbose:
                    _print_verbose_update(node_name, node_update)

                final_state = node_update  # keep last update for verdict fallback
        except Exception as exc:
            e2e_s = time.monotonic() - t_start
            telemetry.emit(
                "verdict",
                cve_id=entry["id"],
                verdict="error",
                e2e_latency_s=round(e2e_s, 2),
                error=str(exc),
            )
            return {
                "cve_id": entry["id"],
                "package": entry["package"],
                "vuln_type": entry["vuln_type"],
                "verdict": "error",
                "e2e_latency_s": round(e2e_s, 2),
                "log": str(telemetry.path),
                "error": str(exc),
            }

        e2e_s = time.monotonic() - t_start

        # LangGraph's stream() doesn't give us the complete merged state in the
        # last event — invoke the compiled graph result via the state snapshot.
        # Re-read verdict from the last finalize update.
        verdict = (final_state or {}).get("verdict", "error")

        telemetry.emit(
            "verdict",
            cve_id=entry["id"],
            verdict=verdict,
            e2e_latency_s=round(e2e_s, 2),
        )

        return {
            "cve_id": entry["id"],
            "package": entry["package"],
            "vuln_type": entry["vuln_type"],
            "verdict": verdict,
            "e2e_latency_s": round(e2e_s, 2),
            "log": str(telemetry.path),
        }


def print_result(result: dict) -> None:
    verdict = result["verdict"]
    color = {"verified": "green", "unverified": "yellow", "error": "red"}.get(verdict, "white")
    console.print(
        f"\n  Verdict: [{color}]{verdict.upper()}[/{color}]  |  "
        f"E2E latency: {result['e2e_latency_s']}s  |  "
        f"Log: {result['log']}\n"
    )
    if verdict == "error" and result.get("error"):
        console.print(f"  [red]Error:[/red] {result['error']}\n")


def export_run_csv(output_dir: Path, csv_path: Path | None = None, label: str = "") -> Path | None:
    """
    Export the same flat CSV produced by scripts/analyze_results.py.

    The import supports both execution styles:
      python scripts/run_avva.py        -> import from sibling module
      python -m scripts.run_avva        -> import from package namespace
    """
    try:
        from scripts.analyze_results import export_csv, load_all_runs
    except ModuleNotFoundError:
        from analyze_results import export_csv, load_all_runs

    runs = load_all_runs(output_dir)
    if not runs:
        console.print(f"[yellow]No telemetry logs found for CSV export in {output_dir}[/yellow]")
        return None

    if csv_path is None:
        csv_path = output_dir / f"{output_dir.name or 'results'}.csv"
    if not label:
        label = output_dir.name

    export_csv(runs, csv_path, label)
    return csv_path


def _server_metrics_context(
    output_dir: Path,
    collect: bool,
    metrics_url: str,
    interval_s: float,
):
    if not collect:
        return nullcontext(None)

    try:
        from scripts.server_metrics import (
            ServerMetricsCollector,
            metrics_url_from_base_url,
        )
    except ModuleNotFoundError:
        from server_metrics import ServerMetricsCollector, metrics_url_from_base_url

    base_url = os.getenv("AVVA_BASE_URL", "")
    resolved_metrics_url = metrics_url or metrics_url_from_base_url(base_url)
    collector = ServerMetricsCollector(
        metrics_url=resolved_metrics_url,
        output_dir=output_dir / "server_metrics",
        interval_s=interval_s,
        model=os.getenv("AVVA_MODEL", ""),
        condition=output_dir.name,
    )

    class _CollectorContext:
        def __enter__(self):
            return collector.start()

        def __exit__(self, *_):
            collector.stop()
            return False

    return _CollectorContext()


# ── Commands ──────────────────────────────────────────────────────────────────

@app.command()
def main(
    cve: str = typer.Option(None, "--cve", help="Single CVE ID to verify"),
    benchmark: Path = typer.Option(
        None, "--benchmark", help="Run all entries in this benchmark JSON"
    ),
    benchmark_file: Path = typer.Option(
        DEFAULT_BENCHMARK, "--benchmark-file", help="Benchmark file for --cve lookups"
    ),
    output: Path = typer.Option(
        Path("results"), "--output", "-o", help="Output directory for telemetry logs"
    ),
    max_retries: int = typer.Option(
        int(os.getenv("AVVA_MAX_RETRIES", "5")),
        "--max-retries",
        help="Max reflection iterations per CVE",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Print model-visible state, PoC scripts, TTFT, and sandbox output.",
    ),
    csv_out: Path = typer.Option(
        None,
        "--csv",
        help="CSV path to write after the run. Defaults to <output>/<output-name>.csv.",
    ),
    collect_server_metrics: bool = typer.Option(
        _default_collect_server_metrics(),
        "--collect-server-metrics/--no-collect-server-metrics",
        help="Poll the vLLM /metrics endpoint into <output>/server_metrics.",
    ),
    server_metrics_url: str = typer.Option(
        os.getenv("AVVA_SERVER_METRICS_URL", ""),
        "--server-metrics-url",
        help="Explicit metrics URL. Defaults to AVVA_BASE_URL with path /metrics.",
    ),
    server_metrics_interval: float = typer.Option(
        float(os.getenv("AVVA_SERVER_METRICS_INTERVAL", "10")),
        "--server-metrics-interval",
        help="Seconds between vLLM /metrics snapshots.",
    ),
) -> None:
    if not cve and not benchmark:
        console.print("[red]Error:[/red] Provide --cve <ID> or --benchmark <file>.")
        raise typer.Exit(code=1)

    console.rule("[bold]AVVA — Automated Vulnerability Verification Agent[/bold]")
    console.print(
        f"  Backend: [cyan]{os.getenv('AVVA_BASE_URL', 'https://api.openai.com/v1')}[/cyan]  "
        f"Model: [cyan]{os.getenv('AVVA_MODEL', 'gpt-4o')}[/cyan]  "
        f"Max retries: {max_retries}\n"
    )
    if collect_server_metrics:
        console.print(
            f"  Server metrics: [cyan]enabled[/cyan]  "
            f"Interval: {server_metrics_interval}s  "
            f"Output: {output / 'server_metrics'}\n"
        )

    entries = load_entries(benchmark_file)

    if cve:
        targets = [find_entry(entries, cve)]
    else:
        targets = load_entries(benchmark)

    with _server_metrics_context(
        output,
        collect_server_metrics,
        server_metrics_url,
        server_metrics_interval,
    ):
        results = []
        for entry in targets:
            console.print(
                f"[bold]{entry['id']}[/bold]  {entry['package']}  ({entry['vuln_type']})"
            )
            try:
                result = run_one(entry, max_retries, output, verbose)
            except Exception as exc:
                console.print(f"  [red]Agent crashed:[/red] {exc}")
                result = {
                    "cve_id": entry["id"],
                    "package": entry["package"],
                    "vuln_type": entry["vuln_type"],
                    "verdict": "error",
                    "e2e_latency_s": 0.0,
                    "log": "",
                }
            print_result(result)
            results.append(result)

        if len(results) > 1:
            _print_summary(results)

        export_run_csv(output, csv_out)


def _print_summary(results: list[dict]) -> None:
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("CVE", style="cyan")
    table.add_column("Package")
    table.add_column("Type")
    table.add_column("Verdict")
    table.add_column("Latency (s)", justify="right")

    for r in results:
        verdict = r["verdict"]
        color = {"verified": "green", "unverified": "yellow", "error": "red"}.get(verdict, "white")
        table.add_row(
            r["cve_id"],
            r["package"],
            r["vuln_type"],
            f"[{color}]{verdict}[/{color}]",
            str(r["e2e_latency_s"]),
        )

    console.print()
    console.rule("Summary")
    console.print(table)

    verified = sum(1 for r in results if r["verdict"] == "verified")
    console.print(f"  {verified}/{len(results)} verified\n")


if __name__ == "__main__":
    app()
