"""
Structured telemetry for AVVA agent runs.

Every significant event — LLM calls, sandbox executions, verdicts — is
written as a single JSON line to results/run_<id>.jsonl. This lets the
analysis script (scripts/analyze_results.py) reconstruct the full timing
breakdown for any run without any additional instrumentation.

Usage:
    with make_telemetry("CVE-2023-40267") as t:
        t.emit("llm_call_start", node="analyze", iteration=0)
        ...
        t.emit("verdict", verdict="verified", e2e_latency_s=42.1)

Event schema (all events share these base fields):
    event   str     event name (see constants below)
    ts      float   Unix timestamp (time.time())
    + any additional keyword arguments passed to emit()

Known event names (add new ones freely, but keep them consistent):
    llm_call_start          node, iteration
    llm_call_complete       node, iteration, ttft_s, total_tokens, generation_time_s
    sandbox_provision_complete  cve_id, iteration, provisioning_ms
    sandbox_exec_complete   cve_id, iteration, exit_code, timed_out, execution_ms, setup_error
    verdict                 cve_id, verdict, total_iterations, e2e_latency_s
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path


class Telemetry:
    """Writes newline-delimited JSON events to a single run log file."""

    def __init__(self, run_id: str, results_dir: Path | None = None) -> None:
        if results_dir is None:
            results_dir = Path(os.getenv("AVVA_RESULTS_DIR", "results"))
        results_dir.mkdir(parents=True, exist_ok=True)
        self._path = results_dir / f"run_{run_id}.jsonl"
        self._fh = self._path.open("a", encoding="utf-8")

    def emit(self, event: str, **fields) -> None:
        """Write one structured event. All keyword args are included in the JSON."""
        record = {"event": event, "ts": time.time(), **fields}
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "Telemetry":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @property
    def path(self) -> Path:
        """Path to the JSONL log file."""
        return self._path


def make_telemetry(cve_id: str, results_dir: Path | None = None) -> Telemetry:
    """
    Create a Telemetry instance for a single agent run.

    The run ID encodes the CVE and a timestamp so concurrent runs don't
    clobber each other's log files.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{cve_id}_{timestamp}"
    return Telemetry(run_id, results_dir)
