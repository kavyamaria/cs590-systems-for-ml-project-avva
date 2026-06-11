import json
from pathlib import Path

from scripts.validate_benchmark import _scaffold_errors

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_checked_in_benchmark_has_complete_scaffolds_and_existing_oracles():
    benchmark = json.loads((REPO_ROOT / "data" / "benchmark.json").read_text())

    for entry in benchmark["entries"]:
        assert _scaffold_errors(entry) == [], entry["id"]
        if entry.get("oracle_path"):
            assert (REPO_ROOT / entry["oracle_path"]).exists(), entry["id"]


def test_scaffold_errors_accept_complete_scaffold():
    entry = {
        "scaffold": {
            "vulnerable_api": "pkg.api()",
            "trigger": "crafted input",
            "expected_artifact": "marker appears",
            "patched_behavior": "marker absent",
            "constraints": ["local only"],
        }
    }

    assert _scaffold_errors(entry) == []


def test_scaffold_errors_report_missing_fields():
    entry = {"scaffold": {"vulnerable_api": "pkg.api()"}}

    assert _scaffold_errors(entry) == [
        "missing scaffold.expected_artifact",
        "missing scaffold.patched_behavior",
        "missing scaffold.trigger",
    ]


def test_scaffold_errors_require_list_constraints():
    entry = {
        "scaffold": {
            "vulnerable_api": "pkg.api()",
            "trigger": "crafted input",
            "expected_artifact": "marker appears",
            "patched_behavior": "marker absent",
            "constraints": "local only",
        }
    }

    assert _scaffold_errors(entry) == ["scaffold.constraints must be a list"]
