import csv
import json

from scripts.analyze_results import export_csv, load_run


def _write_jsonl(path, events):
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n")


def test_load_run_preserves_provisioning_before_exec(tmp_path):
    path = tmp_path / "run_CVE-TEST_20260530_120000.jsonl"
    _write_jsonl(
        path,
        [
            {"event": "run_start", "cve_id": "CVE-TEST"},
            {
                "event": "sandbox_provision_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "provisioning_ms": 1234.5,
            },
            {
                "event": "sandbox_exec_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "exit_code": 1,
                "execution_ms": 67.0,
                "timed_out": False,
            },
            {"event": "verdict", "cve_id": "CVE-TEST", "verdict": "unverified"},
        ],
    )

    run = load_run(path)

    assert run is not None
    assert run.sandbox_calls[0].provisioning_ms == 1234.5


def test_load_run_preserves_provisioning_after_exec(tmp_path):
    path = tmp_path / "run_CVE-TEST_20260530_120000.jsonl"
    _write_jsonl(
        path,
        [
            {"event": "run_start", "cve_id": "CVE-TEST"},
            {
                "event": "sandbox_exec_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "exit_code": 1,
                "execution_ms": 67.0,
                "timed_out": False,
            },
            {
                "event": "sandbox_provision_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "provisioning_ms": 2345.6,
            },
            {"event": "verdict", "cve_id": "CVE-TEST", "verdict": "unverified"},
        ],
    )

    run = load_run(path)

    assert run is not None
    assert run.sandbox_calls[0].provisioning_ms == 2345.6


def test_export_csv_includes_provisioning_ms(tmp_path):
    path = tmp_path / "run_CVE-TEST_20260530_120000.jsonl"
    _write_jsonl(
        path,
        [
            {"event": "run_start", "cve_id": "CVE-TEST"},
            {
                "event": "llm_call_complete",
                "node": "generate_poc",
                "iteration": 0,
                "ttft_s": 0.4,
                "generation_time_s": 1.2,
            },
            {
                "event": "sandbox_provision_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "provisioning_ms": 3456.7,
            },
            {
                "event": "sandbox_exec_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "exit_code": 1,
                "execution_ms": 89.0,
                "timed_out": False,
                "success_marker_present": False,
                "sandbox_succeeded": False,
                "validation_artifact": "AVVA_ARTIFACT: observed header injection",
                "package_name": "demo",
                "import_name": "demo_module",
                "sandbox_image": "python:3.11-slim",
                "package_spec": "demo<1.0",
                "package_info": "Name: demo\nVersion: 0.9",
                "import_info": "imported demo_module version=0.9",
                "introspection_info": "attributes=foo, bar",
                "failure_stage": "differential_run",
                "progress_score": 4,
                "feedback_summary": "PoC also succeeded on patched package",
                "differential_checked": True,
                "differential_passed": False,
                "differential_error": "PoC also succeeded on patched package",
                "patched_package_spec": "demo==1.0",
                "patched_exit_code": 0,
                "patched_timed_out": False,
                "patched_poc_succeeded": True,
                "patched_import_info": "imported demo_module version=1.0",
                "patched_failure_stage": "",
                "patched_progress_score": 4,
                "patched_feedback_summary": "PoC reached the vulnerable success marker.",
                "patched_stdout": "VULNERABILITY TRIGGERED: patched",
                "poc_script": "print('poc')",
                "stdout": "NOT TRIGGERED: demo",
                "stderr": "",
            },
            {
                "event": "verdict",
                "cve_id": "CVE-TEST",
                "verdict": "unverified",
                "e2e_latency_s": 9.9,
            },
        ],
    )
    run = load_run(path)
    csv_path = tmp_path / "summary.csv"

    export_csv([run], csv_path, label="baseline")

    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["provisioning_ms"] == "3456.7"
    assert rows[0]["success_marker_present"] == "False"
    assert rows[0]["sandbox_succeeded"] == "False"
    assert rows[0]["validation_artifact"] == "AVVA_ARTIFACT: observed header injection"
    assert rows[0]["package_name"] == "demo"
    assert rows[0]["import_name"] == "demo_module"
    assert rows[0]["sandbox_image"] == "python:3.11-slim"
    assert rows[0]["package_spec"] == "demo<1.0"
    assert rows[0]["package_info"] == "Name: demo\nVersion: 0.9"
    assert rows[0]["import_info"] == "imported demo_module version=0.9"
    assert rows[0]["introspection_info"] == "attributes=foo, bar"
    assert rows[0]["failure_stage"] == "differential_run"
    assert rows[0]["progress_score"] == "4"
    assert rows[0]["feedback_summary"] == "PoC also succeeded on patched package"
    assert rows[0]["differential_checked"] == "True"
    assert rows[0]["differential_passed"] == "False"
    assert rows[0]["differential_error"] == "PoC also succeeded on patched package"
    assert rows[0]["patched_package_spec"] == "demo==1.0"
    assert rows[0]["patched_exit_code"] == "0"
    assert rows[0]["patched_poc_succeeded"] == "True"
    assert rows[0]["patched_import_info"] == "imported demo_module version=1.0"
    assert rows[0]["patched_failure_stage"] == ""
    assert rows[0]["patched_progress_score"] == "4"
    assert rows[0]["patched_stdout"] == "VULNERABILITY TRIGGERED: patched"
    assert rows[0]["poc_script"] == "print('poc')"
    assert rows[0]["stdout"] == "NOT TRIGGERED: demo"


def test_export_csv_does_not_attach_sandbox_time_to_analyze(tmp_path):
    path = tmp_path / "run_CVE-TEST_20260530_120000.jsonl"
    _write_jsonl(
        path,
        [
            {"event": "run_start", "cve_id": "CVE-TEST"},
            {
                "event": "llm_call_complete",
                "node": "analyze",
                "iteration": 0,
                "ttft_s": 0.3,
                "generation_time_s": 0.9,
            },
            {
                "event": "llm_call_complete",
                "node": "generate_poc",
                "iteration": 0,
                "ttft_s": 0.4,
                "generation_time_s": 1.2,
            },
            {
                "event": "sandbox_provision_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "provisioning_ms": 3456.7,
            },
            {
                "event": "sandbox_exec_complete",
                "cve_id": "CVE-TEST",
                "iteration": 0,
                "exit_code": 1,
                "execution_ms": 89.0,
                "timed_out": False,
            },
            {
                "event": "verdict",
                "cve_id": "CVE-TEST",
                "verdict": "unverified",
                "e2e_latency_s": 9.9,
            },
        ],
    )
    run = load_run(path)
    csv_path = tmp_path / "summary.csv"

    export_csv([run], csv_path, label="baseline")

    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows_by_node = {row["node"]: row for row in rows}
    assert rows_by_node["analyze"]["provisioning_ms"] == ""
    assert rows_by_node["analyze"]["execution_ms"] == ""
    assert rows_by_node["generate_poc"]["provisioning_ms"] == "3456.7"
    assert rows_by_node["generate_poc"]["execution_ms"] == "89.0"
