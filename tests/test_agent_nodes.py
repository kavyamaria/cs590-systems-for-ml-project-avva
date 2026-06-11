from avva.agent.nodes import (
    _patched_package_spec,
    _strip_code_fences,
    make_execute_node,
    make_reflect_node,
    route_after_execute,
)
from avva.sandbox.executor import SandboxResult


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    def complete(self, messages):
        self.messages.append(messages)
        return self.responses.pop(0), 0.01


def _result(exit_code, stdout=""):
    return SandboxResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr="",
        timed_out=False,
        provisioning_time_ms=0.0,
        execution_time_ms=0.0,
    )


def test_route_reflects_after_first_failed_execution():
    state = {"execution_result": _result(1), "iteration": 1, "max_iterations": 5}

    assert route_after_execute(state) == "reflect"


def test_route_finalizes_after_retry_budget_is_exhausted():
    state = {"execution_result": _result(1), "iteration": 6, "max_iterations": 5}

    assert route_after_execute(state) == "finalize"


def test_route_finalizes_on_success():
    state = {
        "execution_result": _result(0, stdout="VULNERABILITY TRIGGERED: demo"),
        "iteration": 1,
        "max_iterations": 5,
    }

    assert route_after_execute(state) == "finalize"


def test_route_reflects_when_differential_rejects_success():
    result = _result(0, stdout="VULNERABILITY TRIGGERED: demo")
    result.differential_checked = True
    result.differential_passed = False
    result.differential_error = "PoC also succeeded on patched package"
    state = {"execution_result": result, "iteration": 1, "max_iterations": 5}

    assert route_after_execute(state) == "reflect"


def test_route_reflects_on_exit_zero_without_success_marker():
    state = {"execution_result": _result(0), "iteration": 1, "max_iterations": 5}

    assert route_after_execute(state) == "reflect"


def test_execute_node_does_not_clone_repo_by_default(monkeypatch):
    captured = {}

    def fake_run_in_sandbox(config, **_):
        captured["repo_url"] = config.repo_url
        captured["requires_git"] = config.requires_git
        captured["package_name"] = config.package_name
        return _result(1)

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "vulnerable_version": "<1.0",
                "repo_url": "https://example.com/repo.git",
            },
            "poc_script": "print('hello')",
            "iteration": 0,
        }
    )

    assert captured["repo_url"] == ""
    assert captured["requires_git"] is False
    assert captured["package_name"] == "demo"


def test_execute_node_clones_repo_when_required(monkeypatch):
    captured = {}

    def fake_run_in_sandbox(config, **_):
        captured["repo_url"] = config.repo_url
        captured["requires_git"] = config.requires_git
        return _result(1)

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "vulnerable_version": "<1.0",
                "repo_url": "https://example.com/repo.git",
                "requires_repo_clone": True,
            },
            "poc_script": "print('hello')",
            "iteration": 0,
        }
    )

    assert captured["repo_url"] == "https://example.com/repo.git"
    assert captured["requires_git"] is False


def test_execute_node_installs_git_without_cloning_repo(monkeypatch):
    captured = {}

    def fake_run_in_sandbox(config, **_):
        captured["repo_url"] = config.repo_url
        captured["requires_git"] = config.requires_git
        return _result(1)

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "gitpython",
                "vulnerable_version": "<3.1.32",
                "repo_url": "https://example.com/repo.git",
                "requires_git": True,
            },
            "poc_script": "print('hello')",
            "iteration": 0,
        }
    )

    assert captured["repo_url"] == ""
    assert captured["requires_git"] is True


def test_execute_node_uses_entry_sandbox_image(monkeypatch):
    captured = {}

    def fake_run_in_sandbox(config, **_):
        captured["image"] = config.image
        return _result(1)

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "vulnerable_version": "<1.0",
                "repo_url": "https://example.com/repo.git",
                "sandbox_image": "python:3.9-slim",
            },
            "poc_script": "print('hello')",
            "iteration": 0,
        }
    )

    assert captured["image"] == "python:3.9-slim"


def test_execute_node_passes_import_name(monkeypatch):
    captured = {}

    def fake_run_in_sandbox(config, **_):
        captured["import_name"] = config.import_name
        return _result(1)

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "Jinja2",
                "vulnerable_version": "<3.1.3",
                "repo_url": "https://example.com/repo.git",
                "import_name": "jinja2",
            },
            "poc_script": "print('hello')",
            "iteration": 0,
        }
    )

    assert captured["import_name"] == "jinja2"


def test_strip_code_fences_handles_closed_fence():
    assert _strip_code_fences("```python\nprint('ok')\n```") == "print('ok')"


def test_strip_code_fences_handles_unclosed_fence():
    assert _strip_code_fences("```python\nprint('ok')") == "print('ok')"


def test_patched_package_spec_uses_first_fixed_release():
    report = {
        "package": "urllib3",
        "patched_version": "1.26.18 / 2.0.7",
    }

    assert _patched_package_spec(report) == "urllib3==1.26.18"


def test_execute_node_rejects_poc_that_succeeds_on_patched(monkeypatch):
    calls = []

    def fake_run_in_sandbox(config, **_):
        calls.append(config.package_spec)
        return _result(0, stdout="VULNERABILITY TRIGGERED: demo")

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    update = execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "vulnerable_version": "<1.0",
                "patched_version": "1.0",
                "repo_url": "https://example.com/repo.git",
            },
            "poc_script": "print('hello')",
            "iteration": 0,
        }
    )

    result = update["execution_result"]
    assert calls == ["demo<1.0", "demo==1.0"]
    assert result.poc_succeeded is True
    assert result.succeeded is False
    assert result.differential_checked is True
    assert result.differential_passed is False
    assert "patched" in result.differential_error
    entry = update["history"][0]
    assert entry["patched_exit_code"] == 0
    assert entry["patched_poc_succeeded"] is True
    assert entry["patched_stdout"] == "VULNERABILITY TRIGGERED: demo"
    assert entry["patched_package_spec"] == "demo==1.0"


def test_execute_node_accepts_poc_that_fails_on_patched(monkeypatch):
    calls = []

    def fake_run_in_sandbox(config, **_):
        calls.append(config.package_spec)
        if len(calls) == 1:
            return _result(0, stdout="VULNERABILITY TRIGGERED: demo")
        return _result(1, stdout="NOT TRIGGERED: patched")

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    update = execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "vulnerable_version": "<1.0",
                "patched_version": "1.0",
                "repo_url": "https://example.com/repo.git",
            },
            "poc_script": "print('hello')",
            "iteration": 0,
        }
    )

    result = update["execution_result"]
    assert calls == ["demo<1.0", "demo==1.0"]
    assert result.succeeded is True
    assert result.differential_checked is True
    assert result.differential_passed is True


def test_execute_node_skips_duplicate_poc_without_sandbox(monkeypatch):
    calls = []

    def fake_run_in_sandbox(config, **_):
        calls.append(config.package_spec)
        return _result(1)

    monkeypatch.setattr("avva.agent.nodes.run_in_sandbox", fake_run_in_sandbox)

    execute = make_execute_node()
    update = execute(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "vulnerable_version": "<1.0",
                "patched_version": "1.0",
                "repo_url": "https://example.com/repo.git",
            },
            "poc_script": "print('hello')\n",
            "history": [
                {
                    "iteration": 0,
                    "poc_script": "print('hello')",
                    "exit_code": 1,
                    "stdout": "NOT TRIGGERED",
                    "stderr": "",
                    "timed_out": False,
                    "setup_error": "",
                    "progress_score": 2,
                }
            ],
            "iteration": 1,
        }
    )

    result = update["execution_result"]
    entry = update["history"][0]
    assert calls == []
    assert result.failure_stage == "stagnation_check"
    assert result.progress_score == 2
    assert result.execution_time_ms == 0.0
    assert entry["duplicate_of_iteration"] == 0
    assert update["iteration"] == 2


def test_reflect_regenerates_when_model_returns_duplicate(monkeypatch):
    monkeypatch.setenv("AVVA_REFLECT_REGEN_ATTEMPTS", "2")
    llm = FakeLLM(
        [
            "print('same')",
            "print('same')",
            "print('different')",
        ]
    )
    reflect = make_reflect_node(llm)

    update = reflect(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "ecosystem": "PyPI",
                "vulnerable_version": "<1.0",
                "patched_version": "1.0",
                "vuln_type": "xss",
                "severity": "MEDIUM",
                "cvss": 5.0,
                "repo_url": "https://example.com/repo.git",
                "description": "demo",
                "ground_truth": "verified",
                "exploit_hint": "demo",
            },
            "analysis": "analysis",
            "poc_script": "",
            "execution_result": None,
            "history": [
                {
                    "iteration": 0,
                    "poc_script": "print('same')",
                    "exit_code": 1,
                    "stdout": "NOT TRIGGERED",
                    "stderr": "",
                    "timed_out": False,
                    "setup_error": "",
                }
            ],
            "ttft_log": [],
            "iteration": 1,
            "max_iterations": 5,
            "verdict": None,
        }
    )

    assert update["poc_script"] == "print('different')"
    assert len(update["ttft_log"]) == 3
    assert len(llm.messages) == 3
    assert "identical to failed attempt 1" in llm.messages[1][-1]["content"]


def test_reflect_returns_duplicate_after_regen_budget(monkeypatch):
    monkeypatch.setenv("AVVA_REFLECT_REGEN_ATTEMPTS", "1")
    llm = FakeLLM(["print('same')", "print('same')"])
    reflect = make_reflect_node(llm)

    update = reflect(
        {
            "vuln_report": {
                "id": "CVE-TEST",
                "package": "demo",
                "ecosystem": "PyPI",
                "vulnerable_version": "<1.0",
                "patched_version": "1.0",
                "vuln_type": "xss",
                "severity": "MEDIUM",
                "cvss": 5.0,
                "repo_url": "https://example.com/repo.git",
                "description": "demo",
                "ground_truth": "verified",
                "exploit_hint": "demo",
            },
            "analysis": "analysis",
            "poc_script": "",
            "execution_result": None,
            "history": [
                {
                    "iteration": 0,
                    "poc_script": "print('same')",
                    "exit_code": 1,
                    "stdout": "NOT TRIGGERED",
                    "stderr": "",
                    "timed_out": False,
                    "setup_error": "",
                }
            ],
            "ttft_log": [],
            "iteration": 1,
            "max_iterations": 5,
            "verdict": None,
        }
    )

    assert update["poc_script"] == "print('same')"
    assert len(update["ttft_log"]) == 2
