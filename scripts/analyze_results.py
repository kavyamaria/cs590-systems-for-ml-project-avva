"""
Parse AVVA telemetry JSONL files and produce latency breakdown tables.

This script is the bridge between raw telemetry logs and the analysis
notebook (notebooks/analysis.ipynb). It reads one or more JSONL run logs,
reconstructs per-turn timing records, and exports a flat CSV that the
notebook can load directly for charting.

Key metrics extracted:
    TTFT per LLM call   — the primary metric for the prefix caching experiment
    generation_time_s   — full generation time (TTFT + decoding)
    provisioning_ms     — Docker container spin-up time
    execution_ms        — PoC script execution time inside the container
    e2e_latency_s       — total wall-clock time per CVE run

Usage:
    # Summarize all runs in the default results directory
    python scripts/analyze_results.py

    # Specify a directory and export CSV
    python scripts/analyze_results.py --results results/ --csv results/summary.csv

    # Compare two directories (e.g., baseline vs. prefix-cached runs)
    python scripts/analyze_results.py \\
        --results results/baseline/ \\
        --label baseline \\
        --csv results/baseline.csv

    python scripts/analyze_results.py \\
        --results results/optimized/ \\
        --label optimized \\
        --csv results/optimized.csv
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import typer
from rich import box
from rich.console import Console
from rich.table import Table

console = Console()
app = typer.Typer(add_completion=False)

DEFAULT_RESULTS = Path("results")


def _number_or_zero(value) -> float:
    return value if isinstance(value, int | float) else 0.0


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class LLMCallRecord:
    run_id: str
    cve_id: str
    node: str
    iteration: int
    ttft_s: float
    generation_time_s: float


@dataclass
class SandboxCallRecord:
    run_id: str
    cve_id: str
    iteration: int
    exit_code: int
    execution_ms: float
    provisioning_ms: float
    timed_out: bool
    setup_error: str
    success_marker_present: bool
    poc_succeeded: bool
    sandbox_succeeded: bool
    validation_artifact: str
    package_name: str
    import_name: str
    sandbox_image: str
    package_spec: str
    package_info: str
    import_info: str
    introspection_info: str
    failure_stage: str
    progress_score: int
    feedback_summary: str
    duplicate_of_iteration: int | str
    differential_checked: bool
    differential_passed: bool
    differential_error: str
    patched_package_spec: str
    patched_exit_code: int | str
    patched_timed_out: bool | str
    patched_setup_error: str
    patched_success_marker_present: bool | str
    patched_poc_succeeded: bool | str
    patched_validation_artifact: str
    patched_package_info: str
    patched_import_info: str
    patched_introspection_info: str
    patched_failure_stage: str
    patched_progress_score: int | str
    patched_feedback_summary: str
    patched_stdout: str
    patched_stderr: str
    patched_execution_ms: float | str
    patched_provisioning_ms: float | str
    poc_script: str
    stdout: str
    stderr: str


@dataclass
class RunSummary:
    run_id: str
    cve_id: str
    verdict: str
    e2e_latency_s: float
    total_iterations: int
    llm_calls: list[LLMCallRecord] = field(default_factory=list)
    sandbox_calls: list[SandboxCallRecord] = field(default_factory=list)

    @property
    def total_llm_time_s(self) -> float:
        return sum(c.generation_time_s for c in self.llm_calls)

    @property
    def total_docker_time_s(self) -> float:
        return sum(
            (
                c.execution_ms
                + c.provisioning_ms
                + _number_or_zero(c.patched_execution_ms)
                + _number_or_zero(c.patched_provisioning_ms)
            ) / 1000
            for c in self.sandbox_calls
        )

    @property
    def mean_ttft_s(self) -> float:
        calls = self.llm_calls
        return sum(c.ttft_s for c in calls) / len(calls) if calls else 0.0

    @property
    def ttft_by_iteration(self) -> dict[int, float]:
        """Mean TTFT for LLM calls grouped by iteration index."""
        buckets: dict[int, list[float]] = {}
        for c in self.llm_calls:
            buckets.setdefault(c.iteration, []).append(c.ttft_s)
        return {it: sum(v) / len(v) for it, v in sorted(buckets.items())}


# ── Parsing ───────────────────────────────────────────────────────────────────

def _run_id_from_path(path: Path) -> str:
    # Filename: run_CVE-2023-40267_20260519_143022.jsonl
    return path.stem.removeprefix("run_")


def load_run(path: Path) -> RunSummary | None:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not events:
        return None

    run_id = _run_id_from_path(path)

    # Extract fields from specific events
    cve_id = ""
    verdict = "unknown"
    e2e_latency_s = 0.0
    total_iterations = 0
    llm_calls: list[LLMCallRecord] = []
    sandbox_calls: list[SandboxCallRecord] = []
    provisioning_by_iteration: dict[int, float] = {}

    for e in events:
        ev = e.get("event", "")

        if ev == "run_start":
            cve_id = e.get("cve_id", "")

        elif ev == "llm_call_complete":
            node = e.get("node", "")
            iteration = e.get("iteration", 0)
            llm_calls.append(LLMCallRecord(
                run_id=run_id,
                cve_id=cve_id,
                node=node,
                iteration=iteration,
                ttft_s=e.get("ttft_s", 0.0),
                generation_time_s=e.get("generation_time_s", 0.0),
            ))

        elif ev == "sandbox_exec_complete":
            iteration = e.get("iteration", 0)
            exit_code = e.get("exit_code", -1)
            timed_out = e.get("timed_out", False)
            setup_error = e.get("setup_error") or ""
            stdout = e.get("stdout") or ""
            success_marker_present = e.get(
                "success_marker_present",
                "VULNERABILITY TRIGGERED" in stdout,
            )
            poc_succeeded = e.get(
                "poc_succeeded",
                exit_code == 0
                and not timed_out
                and not setup_error
                and success_marker_present,
            )
            sandbox_succeeded = e.get(
                "sandbox_succeeded",
                poc_succeeded,
            )
            sandbox_calls.append(SandboxCallRecord(
                run_id=run_id,
                cve_id=e.get("cve_id", cve_id),
                iteration=iteration,
                exit_code=exit_code,
                execution_ms=e.get("execution_ms", 0.0),
                provisioning_ms=provisioning_by_iteration.get(iteration, 0.0),
                timed_out=timed_out,
                setup_error=setup_error,
                success_marker_present=success_marker_present,
                poc_succeeded=poc_succeeded,
                sandbox_succeeded=sandbox_succeeded,
                validation_artifact=e.get("validation_artifact") or "",
                package_name=e.get("package_name") or "",
                import_name=e.get("import_name") or "",
                sandbox_image=e.get("sandbox_image") or "",
                package_spec=e.get("package_spec") or "",
                package_info=e.get("package_info") or "",
                import_info=e.get("import_info") or "",
                introspection_info=e.get("introspection_info") or "",
                failure_stage=e.get("failure_stage") or "",
                progress_score=e.get("progress_score", 0),
                feedback_summary=e.get("feedback_summary") or "",
                duplicate_of_iteration=e.get("duplicate_of_iteration", ""),
                differential_checked=e.get("differential_checked", False),
                differential_passed=e.get("differential_passed", False),
                differential_error=e.get("differential_error") or "",
                patched_package_spec=e.get("patched_package_spec") or "",
                patched_exit_code=e.get("patched_exit_code", ""),
                patched_timed_out=e.get("patched_timed_out", ""),
                patched_setup_error=e.get("patched_setup_error") or "",
                patched_success_marker_present=e.get(
                    "patched_success_marker_present", ""
                ),
                patched_poc_succeeded=e.get("patched_poc_succeeded", ""),
                patched_validation_artifact=e.get("patched_validation_artifact") or "",
                patched_package_info=e.get("patched_package_info") or "",
                patched_import_info=e.get("patched_import_info") or "",
                patched_introspection_info=e.get("patched_introspection_info") or "",
                patched_failure_stage=e.get("patched_failure_stage") or "",
                patched_progress_score=e.get("patched_progress_score", ""),
                patched_feedback_summary=e.get("patched_feedback_summary") or "",
                patched_stdout=e.get("patched_stdout") or "",
                patched_stderr=e.get("patched_stderr") or "",
                patched_execution_ms=e.get("patched_execution_ms", ""),
                patched_provisioning_ms=e.get("patched_provisioning_ms", ""),
                poc_script=e.get("poc_script") or "",
                stdout=stdout,
                stderr=e.get("stderr") or "",
            ))

        elif ev == "sandbox_provision_complete":
            it = e.get("iteration", 0)
            provisioning_by_iteration[it] = e.get("provisioning_ms", 0.0)
            for call in sandbox_calls:
                if call.iteration == it and call.provisioning_ms == 0.0:
                    call.provisioning_ms = provisioning_by_iteration[it]

        elif ev == "verdict":
            cve_id = e.get("cve_id", cve_id)
            verdict = e.get("verdict", "unknown")
            e2e_latency_s = e.get("e2e_latency_s", 0.0)

    for call in sandbox_calls:
        if call.provisioning_ms == 0.0:
            call.provisioning_ms = provisioning_by_iteration.get(call.iteration, 0.0)

    total_iterations = len(sandbox_calls)

    return RunSummary(
        run_id=run_id,
        cve_id=cve_id,
        verdict=verdict,
        e2e_latency_s=e2e_latency_s,
        total_iterations=total_iterations,
        llm_calls=llm_calls,
        sandbox_calls=sandbox_calls,
    )


def load_all_runs(results_dir: Path) -> list[RunSummary]:
    runs = []
    for path in sorted(results_dir.glob("run_*.jsonl")):
        run = load_run(path)
        if run:
            runs.append(run)
    return runs


# ── Output ────────────────────────────────────────────────────────────────────

def print_summary_table(runs: list[RunSummary], label: str = "") -> None:
    title = f"Run Summary{' — ' + label if label else ''}"
    table = Table(title=title, box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("CVE", style="cyan")
    table.add_column("Verdict")
    table.add_column("Iters", justify="right")
    table.add_column("E2E (s)", justify="right")
    table.add_column("LLM (s)", justify="right")
    table.add_column("Docker (s)", justify="right")
    table.add_column("Mean TTFT (s)", justify="right")

    for r in runs:
        color = {"verified": "green", "unverified": "yellow", "error": "red"}.get(
            r.verdict, "white"
        )
        table.add_row(
            r.cve_id,
            f"[{color}]{r.verdict}[/{color}]",
            str(r.total_iterations),
            f"{r.e2e_latency_s:.1f}",
            f"{r.total_llm_time_s:.1f}",
            f"{r.total_docker_time_s:.1f}",
            f"{r.mean_ttft_s:.3f}",
        )

    console.print(table)


def print_ttft_table(runs: list[RunSummary], label: str = "") -> None:
    """Print TTFT broken down by iteration — the core prefix caching metric."""
    title = f"TTFT by Iteration{' — ' + label if label else ''}"
    table = Table(title=title, box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("CVE", style="cyan")

    max_iter = max(
        (max(r.ttft_by_iteration.keys(), default=0) for r in runs),
        default=0,
    )
    for i in range(max_iter + 1):
        label_col = "iter 0\n(generate)" if i == 0 else f"iter {i}\n(reflect)"
        table.add_column(label_col, justify="right")

    for r in runs:
        by_iter = r.ttft_by_iteration
        row = [r.cve_id]
        for i in range(max_iter + 1):
            val = by_iter.get(i)
            row.append(f"{val:.3f}" if val is not None else "—")
        table.add_row(*row)

    console.print()
    console.print(table)
    console.print(
        "  [dim]Note: with prefix caching, TTFT should drop significantly "
        "from iter 0 → iter 1+[/dim]\n"
    )


def export_csv(runs: list[RunSummary], path: Path, label: str = "") -> None:
    """Export a flat CSV with one row per LLM call for notebook analysis."""
    rows = []
    for r in runs:
        # Only PoC-producing LLM calls are followed by a sandbox execution.
        sandbox_by_iter = {s.iteration: s for s in r.sandbox_calls}
        for llm in r.llm_calls:
            sandbox = sandbox_by_iter.get(llm.iteration) if llm.node != "analyze" else None
            rows.append({
                "label": label,
                "run_id": r.run_id,
                "cve_id": r.cve_id,
                "verdict": r.verdict,
                "e2e_latency_s": r.e2e_latency_s,
                "node": llm.node,
                "iteration": llm.iteration,
                "ttft_s": llm.ttft_s,
                "generation_time_s": llm.generation_time_s,
                "exit_code": sandbox.exit_code if sandbox else "",
                "execution_ms": sandbox.execution_ms if sandbox else "",
                "provisioning_ms": sandbox.provisioning_ms if sandbox else "",
                "timed_out": sandbox.timed_out if sandbox else "",
                "setup_error": sandbox.setup_error if sandbox else "",
                "success_marker_present": (
                    sandbox.success_marker_present if sandbox else ""
                ),
                "poc_succeeded": sandbox.poc_succeeded if sandbox else "",
                "sandbox_succeeded": sandbox.sandbox_succeeded if sandbox else "",
                "validation_artifact": sandbox.validation_artifact if sandbox else "",
                "package_name": sandbox.package_name if sandbox else "",
                "import_name": sandbox.import_name if sandbox else "",
                "sandbox_image": sandbox.sandbox_image if sandbox else "",
                "package_spec": sandbox.package_spec if sandbox else "",
                "package_info": sandbox.package_info if sandbox else "",
                "import_info": sandbox.import_info if sandbox else "",
                "introspection_info": sandbox.introspection_info if sandbox else "",
                "failure_stage": sandbox.failure_stage if sandbox else "",
                "progress_score": sandbox.progress_score if sandbox else "",
                "feedback_summary": sandbox.feedback_summary if sandbox else "",
                "duplicate_of_iteration": (
                    sandbox.duplicate_of_iteration if sandbox else ""
                ),
                "differential_checked": (
                    sandbox.differential_checked if sandbox else ""
                ),
                "differential_passed": sandbox.differential_passed if sandbox else "",
                "differential_error": sandbox.differential_error if sandbox else "",
                "patched_package_spec": sandbox.patched_package_spec if sandbox else "",
                "patched_exit_code": sandbox.patched_exit_code if sandbox else "",
                "patched_timed_out": sandbox.patched_timed_out if sandbox else "",
                "patched_setup_error": sandbox.patched_setup_error if sandbox else "",
                "patched_success_marker_present": (
                    sandbox.patched_success_marker_present if sandbox else ""
                ),
                "patched_poc_succeeded": (
                    sandbox.patched_poc_succeeded if sandbox else ""
                ),
                "patched_validation_artifact": (
                    sandbox.patched_validation_artifact if sandbox else ""
                ),
                "patched_package_info": sandbox.patched_package_info if sandbox else "",
                "patched_import_info": sandbox.patched_import_info if sandbox else "",
                "patched_introspection_info": (
                    sandbox.patched_introspection_info if sandbox else ""
                ),
                "patched_failure_stage": (
                    sandbox.patched_failure_stage if sandbox else ""
                ),
                "patched_progress_score": (
                    sandbox.patched_progress_score if sandbox else ""
                ),
                "patched_feedback_summary": (
                    sandbox.patched_feedback_summary if sandbox else ""
                ),
                "patched_stdout": sandbox.patched_stdout if sandbox else "",
                "patched_stderr": sandbox.patched_stderr if sandbox else "",
                "patched_execution_ms": sandbox.patched_execution_ms if sandbox else "",
                "patched_provisioning_ms": (
                    sandbox.patched_provisioning_ms if sandbox else ""
                ),
                "poc_script": sandbox.poc_script if sandbox else "",
                "stdout": sandbox.stdout if sandbox else "",
                "stderr": sandbox.stderr if sandbox else "",
            })

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    console.print(f"CSV exported → {path}  ({len(rows)} rows)")


# ── CLI ───────────────────────────────────────────────────────────────────────

@app.command()
def main(
    results: Path = typer.Option(
        DEFAULT_RESULTS, "--results", "-r", help="Directory containing run_*.jsonl files"
    ),
    label: str = typer.Option(
        "", "--label", help="Label for this set of runs (e.g. 'baseline' or 'optimized')"
    ),
    csv_out: Path = typer.Option(
        None, "--csv", help="Export flat CSV to this path for notebook analysis"
    ),
) -> None:
    if not results.exists():
        console.print(f"[red]Error:[/red] {results} does not exist.")
        raise typer.Exit(1)

    runs = load_all_runs(results)
    if not runs:
        console.print(f"[yellow]No run_*.jsonl files found in {results}[/yellow]")
        raise typer.Exit(0)

    console.print(f"\nLoaded {len(runs)} run(s) from {results}\n")
    print_summary_table(runs, label)
    print_ttft_table(runs, label)

    if csv_out:
        export_csv(runs, csv_out, label)


if __name__ == "__main__":
    app()
