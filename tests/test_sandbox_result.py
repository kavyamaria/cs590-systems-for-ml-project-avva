from avva.sandbox.executor import (
    SandboxResult,
    _classify_execution_result,
    _extract_validation_artifact,
)


def _sandbox_result(exit_code=0, stdout="VULNERABILITY TRIGGERED: demo", stderr=""):
    return SandboxResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=False,
        provisioning_time_ms=0.0,
        execution_time_ms=0.0,
    )


def test_succeeded_requires_exit_zero_and_success_marker():
    assert _sandbox_result().succeeded is True
    assert _sandbox_result().poc_succeeded is True
    assert _sandbox_result().success_marker_present is True


def test_succeeded_rejects_exit_zero_without_success_marker():
    assert _sandbox_result(stdout="").succeeded is False
    assert _sandbox_result(stdout="").success_marker_present is False


def test_succeeded_rejects_nonzero_exit_with_success_marker():
    assert _sandbox_result(exit_code=1).succeeded is False


def test_succeeded_rejects_timeout():
    result = _sandbox_result()
    result.timed_out = True

    assert result.succeeded is False


def test_succeeded_rejects_setup_error():
    result = _sandbox_result()
    result.setup_error = "pip failed"

    assert result.succeeded is False


def test_succeeded_rejects_differential_false_positive():
    result = _sandbox_result()
    result.differential_checked = True
    result.differential_passed = False
    result.differential_error = "PoC also succeeded on patched package"

    assert result.poc_succeeded is True
    assert result.succeeded is False


def test_succeeded_accepts_differential_pass():
    result = _sandbox_result()
    result.differential_checked = True
    result.differential_passed = True

    assert result.succeeded is True


def test_extract_validation_artifact_lines():
    stdout = (
        "VULNERABILITY TRIGGERED: demo\n"
        "AVVA_ARTIFACT: observed marker one\n"
        "noise\n"
        "AVVA_ARTIFACT: observed marker two\n"
    )

    assert _extract_validation_artifact(stdout) == (
        "AVVA_ARTIFACT: observed marker one\n"
        "AVVA_ARTIFACT: observed marker two"
    )


def test_classify_execution_success_scores_candidate():
    result = _classify_execution_result(_sandbox_result())

    assert result.progress_score == 4
    assert result.failure_stage == ""
    assert "success marker" in result.feedback_summary


def test_classify_execution_clean_exit_without_marker_scores_three():
    result = _classify_execution_result(_sandbox_result(stdout="all done"))

    assert result.progress_score == 3
    assert result.failure_stage == "exploit_run"


def test_classify_execution_failure_scores_two():
    result = _classify_execution_result(
        _sandbox_result(exit_code=1, stdout="", stderr="AttributeError: missing")
    )

    assert result.progress_score == 2
    assert result.failure_stage == "exploit_run"
    assert "AttributeError" in result.feedback_summary
