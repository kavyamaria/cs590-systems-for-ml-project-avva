from avva.agent.prompts import build_analyze_messages, build_reflect_messages


def _base_state():
    return {
        "vuln_report": {
            "id": "CVE-TEST",
            "package": "demo",
            "ecosystem": "PyPI",
            "vulnerable_version": "<1.0",
            "patched_version": "1.0",
            "vuln_type": "xss",
            "severity": "MEDIUM",
            "cvss": 5.0,
            "repo_url": "https://example.com/demo",
            "description": "demo vuln",
            "ground_truth": "verified",
            "exploit_hint": "use the demo API",
            "oracle_path": "data/oracles/not_exposed.py",
            "scaffold": {
                "vulnerable_api": "demo.render(value)",
                "trigger": "value contains unsafe markup",
                "expected_artifact": "rendered output contains marker",
                "patched_behavior": "patched version escapes marker",
                "constraints": ["use only local inputs"],
            },
        },
        "analysis": "",
        "poc_script": "",
        "execution_result": None,
        "history": [],
        "ttft_log": [],
        "iteration": 0,
        "max_iterations": 5,
        "verdict": None,
    }


def test_analyze_prompt_includes_structured_scaffold_without_oracle_path():
    state = _base_state()

    messages = build_analyze_messages(state)
    prompt = messages[-1]["content"]

    assert "Structured reproduction scaffold" in prompt
    assert "Vulnerable API: demo.render(value)" in prompt
    assert "Trigger: value contains unsafe markup" in prompt
    assert "Expected artifact: rendered output contains marker" in prompt
    assert "Patched behavior: patched version escapes marker" in prompt
    assert "- use only local inputs" in prompt
    assert "not_exposed.py" not in prompt


def test_reflect_prompt_summarizes_old_history_and_truncates_recent(monkeypatch):
    monkeypatch.setenv("AVVA_REFLECT_FULL_HISTORY", "2")
    monkeypatch.setenv("AVVA_REFLECT_SCRIPT_CHARS", "20")
    monkeypatch.setenv("AVVA_REFLECT_TEXT_CHARS", "30")
    state = _base_state()
    state["analysis"] = "analysis"
    state["history"] = [
        {
            "iteration": i,
            "poc_script": f"script-{i}-" + ("x" * 100),
            "exit_code": 1,
            "stdout": "stdout-" + ("y" * 100),
            "stderr": "stderr-" + ("z" * 100),
            "timed_out": False,
            "setup_error": "",
            "failure_stage": "exploit_run",
            "progress_score": 2,
            "feedback_summary": f"feedback {i}",
        }
        for i in range(5)
    ]

    messages = build_reflect_messages(state)
    contents = "\n".join(message["content"] for message in messages)

    assert "Earlier failed attempts summary" in contents
    assert "Attempt 1" in contents
    assert "Attempt 3" in contents
    assert "script-0-" not in contents
    assert "script-3-" in contents
    assert "script-4-" in contents
    assert "truncated" in contents


def test_reflect_prompt_history_limits_can_disable_full_turns(monkeypatch):
    monkeypatch.setenv("AVVA_REFLECT_FULL_HISTORY", "0")
    state = _base_state()
    state["history"] = [
        {
            "iteration": 0,
            "poc_script": "print('old')",
            "exit_code": 1,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "setup_error": "",
        }
    ]

    messages = build_reflect_messages(state)
    roles = [message["role"] for message in messages]
    contents = "\n".join(message["content"] for message in messages)

    assert roles.count("assistant") == 1  # only the analysis turn
    assert "Earlier failed attempts summary" in contents
    assert "print('old')" not in contents


def test_reflect_prompt_includes_patched_evidence_for_differential_failure(
    monkeypatch,
):
    monkeypatch.setenv("AVVA_REFLECT_FULL_HISTORY", "1")
    state = _base_state()
    state["history"] = [
        {
            "iteration": 0,
            "poc_script": "print('same on both')",
            "exit_code": 0,
            "stdout": "VULNERABILITY TRIGGERED: vulnerable output",
            "stderr": "",
            "timed_out": False,
            "setup_error": "",
            "failure_stage": "differential_run",
            "progress_score": 4,
            "feedback_summary": "PoC also succeeded on patched package",
            "differential_checked": True,
            "differential_passed": False,
            "differential_error": "PoC also succeeded on patched package",
            "patched_package_spec": "demo==1.0",
            "patched_exit_code": 0,
            "patched_timed_out": False,
            "patched_stdout": "VULNERABILITY TRIGGERED: patched output",
            "patched_stderr": "patched stderr",
            "patched_poc_succeeded": True,
            "patched_feedback_summary": "patched also printed marker",
            "patched_validation_artifact": "patched artifact",
        }
    ]

    messages = build_reflect_messages(state)
    contents = "\n".join(message["content"] for message in messages)

    assert "Patched package: demo==1.0" in contents
    assert "Patched PoC succeeded: True" in contents
    assert "Patched stdout:" in contents
    assert "VULNERABILITY TRIGGERED: patched output" in contents
    assert "Do not reuse that success predicate" in contents
    assert "patched stdout/artifact above" in contents


def test_reflect_prompt_includes_stagnation_feedback(monkeypatch):
    monkeypatch.setenv("AVVA_REFLECT_FULL_HISTORY", "1")
    state = _base_state()
    state["history"] = [
        {
            "iteration": 1,
            "poc_script": "print('same')",
            "exit_code": 1,
            "stdout": "NOT TRIGGERED: generated PoC was unchanged",
            "stderr": "",
            "timed_out": False,
            "setup_error": "",
            "failure_stage": "stagnation_check",
            "progress_score": 2,
            "feedback_summary": "Generated PoC is identical",
            "duplicate_of_iteration": 0,
        }
    ]

    messages = build_reflect_messages(state)
    roles = [message["role"] for message in messages]
    contents = "\n".join(message["content"] for message in messages)

    assert "Stagnation check" in contents
    assert "unchanged from attempt 1" in contents
    assert "Make a substantive code change" in contents
    assert roles.count("assistant") == 1  # only analysis; duplicate code is feedback-only
