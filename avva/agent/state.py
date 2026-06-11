"""
State types for the AVVA LangGraph agent.

AgentState is the single dict passed between all nodes. LangGraph merges
each node's return dict into the state; fields not returned are unchanged.

Fields annotated with operator.add use list concatenation as the merge
strategy — nodes append by returning a single-element list, e.g.:
    return {"ttft_log": [0.42]}
LangGraph will concatenate that into the running list automatically.
"""

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

from avva.sandbox.executor import SandboxResult

Verdict = Literal["verified", "unverified", "error"]


class VulnReport(TypedDict):
    """One entry from data/benchmark.json."""

    id: str                   # CVE identifier, e.g. "CVE-2023-40267"
    package: str              # PyPI package name
    ecosystem: str
    vulnerable_version: str   # pip version constraint, e.g. "<3.1.32"
    patched_version: str
    vuln_type: str            # e.g. "command_injection", "xss"
    severity: str
    cvss: float
    repo_url: str
    requires_git: NotRequired[bool]
    requires_repo_clone: NotRequired[bool]
    import_name: NotRequired[str]
    sandbox_image: NotRequired[str]
    description: str
    ground_truth: str         # "verified" | "unverified" (manual label)
    exploit_hint: str         # non-solution hint for the agent
    oracle_path: NotRequired[str]
    scaffold: NotRequired["VulnScaffold"]


class VulnScaffold(TypedDict, total=False):
    """Structured non-oracle guidance for a benchmark entry."""

    vulnerable_api: str
    trigger: str
    expected_artifact: str
    patched_behavior: str
    constraints: list[str]


class HistoryEntry(TypedDict):
    """Record of one completed iteration (PoC + sandbox result)."""

    iteration: int
    poc_script: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    setup_error: str
    failure_stage: NotRequired[str]
    progress_score: NotRequired[int]
    feedback_summary: NotRequired[str]
    import_info: NotRequired[str]
    introspection_info: NotRequired[str]
    differential_checked: NotRequired[bool]
    differential_passed: NotRequired[bool]
    differential_error: NotRequired[str]
    duplicate_of_iteration: NotRequired[int]
    patched_package_spec: NotRequired[str]
    patched_exit_code: NotRequired[int]
    patched_timed_out: NotRequired[bool]
    patched_setup_error: NotRequired[str]
    patched_stdout: NotRequired[str]
    patched_stderr: NotRequired[str]
    patched_poc_succeeded: NotRequired[bool]
    patched_validation_artifact: NotRequired[str]
    patched_failure_stage: NotRequired[str]
    patched_feedback_summary: NotRequired[str]


class AgentState(TypedDict):
    # ── Input ────────────────────────────────────────────────────────────
    vuln_report: VulnReport

    # ── LLM outputs (replaced each turn) ─────────────────────────────────
    analysis: str       # from the analyze node
    poc_script: str     # from generate_poc or reflect

    # ── Most recent sandbox result (replaced each turn) ───────────────────
    execution_result: SandboxResult | None

    # ── Accumulated lists (LangGraph concatenates via operator.add) ────────
    # Each node that calls the LLM returns {"ttft_log": [ttft_seconds]}.
    # Each execute node returns {"history": [HistoryEntry]}.
    history: Annotated[list[HistoryEntry], operator.add]
    ttft_log: Annotated[list[float], operator.add]

    # ── Loop control ──────────────────────────────────────────────────────
    iteration: int        # incremented by the execute node after each run
    max_iterations: int   # retry budget; defaults to AVVA_MAX_RETRIES

    # ── Terminal output ────────────────────────────────────────────────────
    verdict: Verdict | None


def initial_state(report: VulnReport, max_iterations: int = 5) -> AgentState:
    """Build the starting state for a new agent run."""
    return AgentState(
        vuln_report=report,
        analysis="",
        poc_script="",
        execution_result=None,
        history=[],
        ttft_log=[],
        iteration=0,
        max_iterations=max_iterations,
        verdict=None,
    )
