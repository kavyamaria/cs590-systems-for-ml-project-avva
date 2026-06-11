"""
LangGraph node functions for the AVVA agent.

Every public function is a factory that returns a node callable:

    node_fn = make_analyze_node(llm, telemetry)
    graph.add_node("analyze", node_fn)

The factory pattern injects the LLM client and telemetry instance via
closure so the node signature stays (state: AgentState) -> dict, which
is what LangGraph expects.

LLMClient protocol
------------------
Any object with this method qualifies:

    def complete(self, messages: list[dict]) -> tuple[str, float]:
        # Returns (response_text, ttft_seconds)

The real implementation lives in avva/llm/client.py (M4). For unit
tests, pass any object that satisfies the protocol.
"""

import os
import re
import time
from typing import TYPE_CHECKING, Protocol

from avva.agent.prompts import (
    build_analyze_messages,
    build_generate_poc_messages,
    build_reflect_messages,
)
from avva.agent.state import AgentState, HistoryEntry, Verdict
from avva.sandbox.executor import SandboxConfig, SandboxResult, run_in_sandbox

if TYPE_CHECKING:
    from avva.telemetry import Telemetry


def _strip_code_fences(text: str) -> str:
    """Strip markdown code fences that models sometimes add despite instructions."""
    text = text.strip()
    match = re.search(r'^```(?:python)?\n(.*?)^```', text, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:python)?\s*", "", text, count=1)
        text = re.sub(r"\s*```$", "", text).strip()
    return text


class LLMClient(Protocol):
    """Interface expected by all LLM-calling nodes. Implemented in avva/llm/client.py."""

    def complete(self, messages: list[dict]) -> tuple[str, float]:
        """
        Call the LLM and stream the response.

        Returns:
            response_text: The full generated text.
            ttft_seconds:  Time to First Token, in seconds. Used for telemetry.
        """
        ...


# ── LLM-calling nodes ─────────────────────────────────────────────────────────

def _llm_node(
    node_name: str,
    build_messages,
    result_key: str,
    llm: LLMClient,
    telemetry: "Telemetry | None",
    postprocess=None,
):
    """
    Shared logic for nodes that make a single LLM call.

    Emits llm_call_start / llm_call_complete telemetry events and
    returns a state update with the LLM response and the TTFT reading.
    """
    def node(state: AgentState) -> dict:
        messages = build_messages(state)

        if telemetry:
            telemetry.emit(
                "llm_call_start",
                node=node_name,
                iteration=state["iteration"],
                n_messages=len(messages),
            )

        t_start = time.monotonic()
        response, ttft_s = llm.complete(messages)
        generation_time_s = time.monotonic() - t_start

        if telemetry:
            telemetry.emit(
                "llm_call_complete",
                node=node_name,
                iteration=state["iteration"],
                ttft_s=round(ttft_s, 4),
                generation_time_s=round(generation_time_s, 3),
            )

        if postprocess is not None:
            response = postprocess(response)

        return {
            result_key: response,
            "ttft_log": [ttft_s],
        }

    node.__name__ = node_name
    return node


def make_analyze_node(llm: LLMClient, telemetry: "Telemetry | None" = None):
    """Analyze the vulnerability report and produce a technical analysis string."""
    return _llm_node("analyze", build_analyze_messages, "analysis", llm, telemetry)


def make_generate_poc_node(llm: LLMClient, telemetry: "Telemetry | None" = None):
    """Generate the initial PoC script based on the analysis."""
    return _llm_node(
        "generate_poc", build_generate_poc_messages, "poc_script", llm, telemetry,
        postprocess=_strip_code_fences,
    )


def make_reflect_node(llm: LLMClient, telemetry: "Telemetry | None" = None):
    """Given a failed execution, generate a revised PoC script."""
    def reflect(state: AgentState) -> dict:
        messages = build_reflect_messages(state)
        ttft_log: list[float] = []

        max_regenerations = _int_from_env("AVVA_REFLECT_REGEN_ATTEMPTS", 2)
        total_attempts = max_regenerations + 1

        for attempt in range(total_attempts):
            node_name = "reflect" if attempt == 0 else "reflect_regenerate"
            if telemetry:
                telemetry.emit(
                    "llm_call_start",
                    node=node_name,
                    iteration=state["iteration"],
                    n_messages=len(messages),
                )

            t_start = time.monotonic()
            response, ttft_s = llm.complete(messages)
            generation_time_s = time.monotonic() - t_start
            ttft_log.append(ttft_s)

            if telemetry:
                telemetry.emit(
                    "llm_call_complete",
                    node=node_name,
                    iteration=state["iteration"],
                    ttft_s=round(ttft_s, 4),
                    generation_time_s=round(generation_time_s, 3),
                )

            response = _strip_code_fences(response)
            duplicate = _duplicate_history_entry(response, state.get("history", []))
            if duplicate is None:
                return {"poc_script": response, "ttft_log": ttft_log}

            if attempt == max_regenerations:
                return {"poc_script": response, "ttft_log": ttft_log}

            messages.extend(
                [
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": (
                            "That response is identical to failed attempt "
                            f"{duplicate['iteration'] + 1}. Return a materially "
                            "different Python script now. Change the vulnerable API "
                            "call, payload construction, control flow, or success "
                            "predicate. Do not return the same source again. Return "
                            "ONLY Python source."
                        ),
                    },
                ]
            )

        return {"poc_script": response, "ttft_log": ttft_log}

    reflect.__name__ = "reflect"
    return reflect


# ── Execute node ──────────────────────────────────────────────────────────────

def _bool_from_env(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _int_from_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return max(int(value), 0)
    except ValueError:
        return default


def _patched_package_spec(report: dict) -> str:
    """
    Convert benchmark patched_version metadata into a pip install spec.

    Some entries list multiple fixed release lines, e.g. "1.26.18 / 2.0.7".
    Use the first concrete version as the differential comparison target.
    """
    patched_version = str(report.get("patched_version") or "")
    match = re.search(r"\d+(?:[.\w+-]*\d)?", patched_version)
    if not match:
        return ""
    return f"{report['package']}=={match.group(0)}"


def _sandbox_image(report: dict) -> str:
    """Return the Docker image for this benchmark entry."""
    return report.get("sandbox_image") or os.getenv(
        "AVVA_SANDBOX_IMAGE", "python:3.11-slim"
    )


def _normalize_poc_for_stagnation(poc_script: str) -> str:
    """Normalize a PoC enough to catch exact resubmissions."""
    return "\n".join(line.rstrip() for line in poc_script.strip().splitlines())


def _duplicate_history_entry(
    poc_script: str,
    history: list[HistoryEntry],
) -> HistoryEntry | None:
    normalized = _normalize_poc_for_stagnation(poc_script)
    if not normalized:
        return None

    for entry in reversed(history):
        if _normalize_poc_for_stagnation(entry["poc_script"]) == normalized:
            return entry
    return None


def _stagnation_result(duplicate: HistoryEntry) -> SandboxResult:
    duplicate_iteration = duplicate["iteration"]
    result = SandboxResult(
        exit_code=1,
        stdout=(
            "NOT TRIGGERED: generated PoC was unchanged from attempt "
            f"{duplicate_iteration + 1}; skipped sandbox execution."
        ),
        stderr="",
        timed_out=False,
        provisioning_time_ms=0.0,
        execution_time_ms=0.0,
    )
    result.failure_stage = "stagnation_check"
    result.progress_score = duplicate.get("progress_score", 0)
    result.feedback_summary = (
        "Generated PoC is identical to a previous failed attempt. "
        "Do not resubmit the same script; make a substantive change to the "
        "trigger, API usage, or success predicate."
    )
    result.duplicate_of_iteration = duplicate_iteration
    return result


def _apply_differential_validation(
    result: SandboxResult,
    patched_result: SandboxResult,
    patched_package_spec: str,
) -> SandboxResult:
    result.differential_checked = True
    result.patched_package_spec = patched_package_spec
    result.patched_result = patched_result

    if patched_result.setup_error:
        result.differential_passed = False
        result.differential_error = (
            "patched run could not be provisioned; cannot validate differential"
        )
        result.failure_stage = "differential_run"
        result.progress_score = max(result.progress_score, 4)
        result.feedback_summary = result.differential_error
    elif patched_result.poc_succeeded:
        result.differential_passed = False
        result.differential_error = (
            "PoC also succeeded on patched package; likely false positive"
        )
        result.failure_stage = "differential_run"
        result.progress_score = max(result.progress_score, 4)
        result.feedback_summary = result.differential_error
    else:
        result.differential_passed = True
        result.differential_error = ""
        result.failure_stage = ""
        result.progress_score = 5
        result.feedback_summary = (
            "PoC succeeded on vulnerable package and failed on patched package."
        )

    return result


def _emit_sandbox_telemetry(
    telemetry: "Telemetry | None",
    result: SandboxResult,
    config: SandboxConfig,
    cve_id: str,
    iteration: int,
    poc_script: str,
) -> None:
    if telemetry is None:
        return

    telemetry.emit(
        "sandbox_provision_complete",
        cve_id=cve_id,
        iteration=iteration,
        provisioning_ms=round(result.provisioning_time_ms, 1),
    )

    patched = result.patched_result
    telemetry.emit(
        "sandbox_exec_complete",
        cve_id=cve_id,
        iteration=iteration,
        exit_code=result.exit_code,
        timed_out=result.timed_out,
        execution_ms=round(result.execution_time_ms, 1),
        setup_error=result.setup_error or None,
        success_marker_present=result.success_marker_present,
        poc_succeeded=result.poc_succeeded,
        sandbox_succeeded=result.succeeded,
        validation_artifact=result.validation_artifact or None,
        package_name=config.package_name or None,
        import_name=config.import_name or None,
        sandbox_image=config.image or None,
        package_spec=config.package_spec,
        package_info=result.package_info or None,
        import_info=result.import_info or None,
        introspection_info=result.introspection_info or None,
        failure_stage=result.failure_stage or None,
        progress_score=result.progress_score,
        feedback_summary=result.feedback_summary or None,
        duplicate_of_iteration=result.duplicate_of_iteration,
        differential_checked=result.differential_checked,
        differential_passed=result.differential_passed,
        differential_error=result.differential_error or None,
        patched_package_spec=result.patched_package_spec or None,
        patched_exit_code=patched.exit_code if patched else None,
        patched_timed_out=patched.timed_out if patched else None,
        patched_setup_error=(patched.setup_error or None) if patched else None,
        patched_success_marker_present=(
            patched.success_marker_present if patched else None
        ),
        patched_poc_succeeded=patched.poc_succeeded if patched else None,
        patched_validation_artifact=(
            (patched.validation_artifact or None) if patched else None
        ),
        patched_package_info=(patched.package_info or None) if patched else None,
        patched_import_info=(patched.import_info or None) if patched else None,
        patched_introspection_info=(
            (patched.introspection_info or None) if patched else None
        ),
        patched_failure_stage=(patched.failure_stage or None) if patched else None,
        patched_progress_score=patched.progress_score if patched else None,
        patched_feedback_summary=(
            (patched.feedback_summary or None) if patched else None
        ),
        patched_stdout=(patched.stdout or None) if patched else None,
        patched_stderr=(patched.stderr or None) if patched else None,
        patched_execution_ms=round(patched.execution_time_ms, 1) if patched else None,
        patched_provisioning_ms=(
            round(patched.provisioning_time_ms, 1) if patched else None
        ),
        stdout=result.stdout if result.stdout else None,
        stderr=result.stderr if result.stderr else None,
        poc_script=poc_script if poc_script else None,
    )

def make_execute_node(telemetry: "Telemetry | None" = None):
    """
    Run the current PoC in a Docker sandbox and record the result.

    Appends a HistoryEntry (used by reflect for context) and increments
    the iteration counter. Does not decide what happens next — that is
    the job of route_after_execute.
    """
    def execute(state: AgentState) -> dict:
        report = state["vuln_report"]
        repo_url = report.get("repo_url", "") if report.get("requires_repo_clone", False) else ""
        config = SandboxConfig(
            package_spec=f"{report['package']}{report['vulnerable_version']}",
            poc_script=state["poc_script"],
            package_name=report["package"],
            import_name=report.get("import_name", ""),
            repo_url=repo_url,
            requires_git=report.get("requires_git", False),
            image=_sandbox_image(report),
        )

        duplicate = None
        if _bool_from_env("AVVA_STAGNATION_CHECK", True):
            duplicate = _duplicate_history_entry(state["poc_script"], state.get("history", []))

        if duplicate is not None:
            result = _stagnation_result(duplicate)
        else:
            result = run_in_sandbox(
                config,
                telemetry=None,
                cve_id=report["id"],
                iteration=state["iteration"],
                poc_script=state["poc_script"],
            )

        if (
            duplicate is None
            and result.poc_succeeded
            and _bool_from_env("AVVA_DIFFERENTIAL_VALIDATION", True)
        ):
            patched_package_spec = _patched_package_spec(report)
            if patched_package_spec:
                patched_config = SandboxConfig(
                    package_spec=patched_package_spec,
                    poc_script=state["poc_script"],
                    package_name=report["package"],
                    import_name=report.get("import_name", ""),
                    repo_url=repo_url,
                    requires_git=report.get("requires_git", False),
                    image=_sandbox_image(report),
                )
                patched_result = run_in_sandbox(
                    patched_config,
                    telemetry=None,
                    cve_id=report["id"],
                    iteration=state["iteration"],
                    poc_script=state["poc_script"],
                )
                result = _apply_differential_validation(
                    result,
                    patched_result,
                    patched_package_spec,
                )
            else:
                result.differential_checked = True
                result.differential_passed = False
                result.differential_error = "no concrete patched_version available"
                result.failure_stage = "differential_run"
                result.progress_score = max(result.progress_score, 4)
                result.feedback_summary = result.differential_error

        _emit_sandbox_telemetry(
            telemetry,
            result,
            config,
            report["id"],
            state["iteration"],
            state["poc_script"],
        )

        entry: HistoryEntry = {
            "iteration": state["iteration"],
            "poc_script": state["poc_script"],
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": result.timed_out,
            "setup_error": result.setup_error,
            "failure_stage": result.failure_stage,
            "progress_score": result.progress_score,
            "feedback_summary": result.feedback_summary,
            "import_info": result.import_info,
            "introspection_info": result.introspection_info,
            "differential_checked": result.differential_checked,
            "differential_passed": result.differential_passed,
            "differential_error": result.differential_error,
        }
        if duplicate is not None:
            entry["duplicate_of_iteration"] = duplicate["iteration"]

        patched = result.patched_result
        if patched is not None:
            entry.update(
                {
                    "patched_package_spec": result.patched_package_spec,
                    "patched_exit_code": patched.exit_code,
                    "patched_timed_out": patched.timed_out,
                    "patched_setup_error": patched.setup_error,
                    "patched_stdout": patched.stdout,
                    "patched_stderr": patched.stderr,
                    "patched_poc_succeeded": patched.poc_succeeded,
                    "patched_validation_artifact": patched.validation_artifact,
                    "patched_failure_stage": patched.failure_stage,
                    "patched_feedback_summary": patched.feedback_summary,
                }
            )

        return {
            "execution_result": result,
            "history": [entry],              # operator.add appends this
            "iteration": state["iteration"] + 1,
        }

    return execute


# ── Finalize node ─────────────────────────────────────────────────────────────

def finalize(state: AgentState) -> dict:
    """
    Determine the final verdict and emit a telemetry event.

    Called when the PoC succeeded or the retry budget is exhausted.
    verdict = "verified"   → exit_code 0, no setup error, no timeout, success marker
    verdict = "error"      → infrastructure failure (Docker, network)
    verdict = "unverified" → ran out of retries without triggering the bug
    """
    result = state.get("execution_result")

    if result is not None and result.succeeded:
        verdict: Verdict = "verified"
    elif result is not None and result.setup_error and state["iteration"] <= 1:
        verdict = "error"
    else:
        verdict = "unverified"

    return {"verdict": verdict}


# ── Router ────────────────────────────────────────────────────────────────────

def route_after_execute(state: AgentState) -> str:
    """
    Conditional edge function called after every execute node run.

    Returns the name of the next node:
      "finalize" — PoC printed the success marker, or retry budget exhausted
      "reflect"  — PoC failed and retries remain
    """
    result = state.get("execution_result")

    if result is not None and result.succeeded:
        return "finalize"

    if state["iteration"] - 1 >= state["max_iterations"]:
        return "finalize"

    return "reflect"
