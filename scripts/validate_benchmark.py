"""
Validate benchmark entries before spending TPU time.

This script checks that each benchmark package can be provisioned in the same
Docker sandbox used by AVVA. By default it performs vulnerable and patched
install/import smoke checks. If an entry defines oracle_path, the script also
runs that PoC against vulnerable and patched versions and requires differential
behavior: vulnerable succeeds, patched fails.

Examples:
    python scripts/validate_benchmark.py --benchmark data/benchmark.json --require-scaffolds
    python scripts/validate_benchmark.py --cve CVE-2024-22195
    python scripts/validate_benchmark.py --json-out results/validation.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from avva.sandbox.executor import SandboxResult

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_BENCHMARK = Path(__file__).parent.parent / "data" / "benchmark.json"
DEFAULT_IMAGE = "python:3.11-slim"
REQUIRED_SCAFFOLD_FIELDS = {
    "vulnerable_api",
    "trigger",
    "expected_artifact",
    "patched_behavior",
}

IMPORT_NAME_OVERRIDES = {
    "Django": "django",
    "gitpython": "git",
    "Jinja2": "jinja2",
    "PyDrive2": "pydrive2",
    "Pygments": "pygments",
    "PyJWT": "jwt",
    "Werkzeug": "werkzeug",
    "python-jose": "jose",
    "python-multipart": "multipart",
}


def _load_entries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    return data["entries"]


def _patched_package_spec(entry: dict[str, Any]) -> str:
    patched_version = str(entry.get("patched_version") or "")
    match = re.search(r"\d+(?:[.\w+-]*\d)?", patched_version)
    if not match:
        return ""
    return f"{entry['package']}=={match.group(0)}"


def _import_name(entry: dict[str, Any]) -> str:
    if entry.get("import_name"):
        return str(entry["import_name"])
    package = str(entry["package"])
    return IMPORT_NAME_OVERRIDES.get(package, package.replace("-", "_").lower())


def _repo_url(entry: dict[str, Any]) -> str:
    if entry.get("requires_repo_clone", False):
        return str(entry.get("repo_url", ""))
    return ""


def _sandbox_image(entry: dict[str, Any]) -> str:
    return str(entry.get("sandbox_image") or os.getenv("AVVA_SANDBOX_IMAGE", DEFAULT_IMAGE))


def _scaffold_errors(entry: dict[str, Any]) -> list[str]:
    scaffold = entry.get("scaffold")
    if not isinstance(scaffold, dict):
        return ["missing scaffold object"]

    errors = [
        f"missing scaffold.{field}"
        for field in sorted(REQUIRED_SCAFFOLD_FIELDS)
        if not str(scaffold.get(field, "")).strip()
    ]
    constraints = scaffold.get("constraints", [])
    if constraints and not isinstance(constraints, list):
        errors.append("scaffold.constraints must be a list")
    return errors


def _smoke_script(entry: dict[str, Any]) -> str:
    module = _import_name(entry)
    package = entry["package"]
    return f"""
import importlib
import importlib.metadata
import sys

package = {package!r}
module = {module!r}

try:
    dist_version = importlib.metadata.version(package)
    imported = importlib.import_module(module)
except Exception as exc:
    print(f"NOT TRIGGERED: smoke import failed: {{type(exc).__name__}}: {{exc}}")
    sys.exit(1)

module_version = getattr(imported, "__version__", "unknown")
print("VULNERABILITY TRIGGERED: benchmark smoke import passed")
artifact = (
    f"AVVA_ARTIFACT: package={{package}} dist_version={{dist_version}} "
    f"module={{module}} module_version={{module_version}}"
)
print(artifact)
sys.exit(0)
""".strip()


def _run(entry: dict[str, Any], package_spec: str, poc_script: str) -> "SandboxResult":
    from avva.sandbox.executor import SandboxConfig, run_in_sandbox

    config = SandboxConfig(
        package_spec=package_spec,
        poc_script=poc_script,
        package_name=entry["package"],
        import_name=_import_name(entry),
        repo_url=_repo_url(entry),
        requires_git=entry.get("requires_git", False),
        image=_sandbox_image(entry),
    )
    return run_in_sandbox(config)


def _summarize_result(result: "SandboxResult") -> dict[str, Any]:
    return {
        "exit_code": result.exit_code,
        "poc_succeeded": result.poc_succeeded,
        "timed_out": result.timed_out,
        "setup_error": result.setup_error,
        "stdout": result.stdout[-2000:],
        "stderr": result.stderr[-2000:],
        "package_info": result.package_info,
    }


def _validate_entry(
    entry: dict[str, Any],
    root: Path,
    require_scaffold: bool = False,
) -> dict[str, Any]:
    vulnerable_spec = f"{entry['package']}{entry['vulnerable_version']}"
    patched_spec = _patched_package_spec(entry)
    smoke = _smoke_script(entry)

    vulnerable_smoke = _run(entry, vulnerable_spec, smoke)
    patched_smoke = _run(entry, patched_spec, smoke) if patched_spec else None

    oracle_path = entry.get("oracle_path")
    oracle_error = ""
    vulnerable_oracle = None
    patched_oracle = None
    if oracle_path:
        path = (root / str(oracle_path)).resolve()
        if not path.exists():
            oracle_error = f"oracle file not found: {path}"
        else:
            oracle_script = path.read_text()
            vulnerable_oracle = _run(entry, vulnerable_spec, oracle_script)
            patched_oracle = (
                _run(entry, patched_spec, oracle_script) if patched_spec else None
            )

    smoke_ok = vulnerable_smoke.poc_succeeded and (
        patched_smoke.poc_succeeded if patched_smoke else False
    )
    oracle_ok = True
    if oracle_path:
        oracle_ok = bool(
            vulnerable_oracle
            and vulnerable_oracle.poc_succeeded
            and patched_oracle
            and not patched_oracle.poc_succeeded
            and not patched_oracle.setup_error
            and not oracle_error
        )
    scaffold_errors = _scaffold_errors(entry)
    scaffold_ok = not scaffold_errors

    return {
        "id": entry["id"],
        "package": entry["package"],
        "vulnerable_spec": vulnerable_spec,
        "patched_spec": patched_spec,
        "image": _sandbox_image(entry),
        "import_name": _import_name(entry),
        "smoke_ok": smoke_ok,
        "oracle_path": oracle_path,
        "oracle_ok": oracle_ok,
        "oracle_error": oracle_error,
        "scaffold_ok": scaffold_ok,
        "scaffold_errors": scaffold_errors,
        "ok": smoke_ok and oracle_ok and (scaffold_ok or not require_scaffold),
        "vulnerable_smoke": _summarize_result(vulnerable_smoke),
        "patched_smoke": _summarize_result(patched_smoke) if patched_smoke else None,
        "vulnerable_oracle": (
            _summarize_result(vulnerable_oracle) if vulnerable_oracle else None
        ),
        "patched_oracle": _summarize_result(patched_oracle) if patched_oracle else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--cve", action="append", default=[], help="CVE ID to validate")
    parser.add_argument("--json-out", type=Path, help="Write full validation JSON")
    parser.add_argument(
        "--require-scaffolds",
        action="store_true",
        help="Fail entries missing structured scaffold metadata.",
    )
    args = parser.parse_args()

    root = args.benchmark.resolve().parent.parent
    entries = _load_entries(args.benchmark)
    if args.cve:
        wanted = {cve.upper() for cve in args.cve}
        entries = [entry for entry in entries if entry["id"].upper() in wanted]

    if not entries:
        print("No benchmark entries selected.", file=sys.stderr)
        sys.exit(1)

    results = []
    for entry in entries:
        print(f"{entry['id']} {entry['package']} ...", flush=True)
        result = _validate_entry(entry, root, require_scaffold=args.require_scaffolds)
        results.append(result)
        status = "OK" if result["ok"] else "FAIL"
        details = []
        if not result["smoke_ok"]:
            details.append("smoke")
        if not result["oracle_ok"]:
            details.append("oracle")
        if args.require_scaffolds and not result["scaffold_ok"]:
            details.append("scaffold")
        suffix = f" ({', '.join(details)})" if details else ""
        print(f"  {status}{suffix}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")

    failed = [result for result in results if not result["ok"]]
    ok_count = len(results) - len(failed)
    print(f"\nValidated {len(results)} entries: {ok_count} OK, {len(failed)} FAIL")
    if failed:
        print("Failing IDs:", ", ".join(result["id"] for result in failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
