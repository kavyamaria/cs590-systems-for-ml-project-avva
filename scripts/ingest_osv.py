"""
Fetch and normalize CVE metadata from the OSV database.

The OSV API is authoritative for affected version ranges and severity scores.
This script merges OSV data into data/benchmark.json, preserving manually
curated fields (ground_truth, exploit_hint) that OSV does not provide.

Usage:
    # Re-fetch OSV data for every entry currently in benchmark.json
    python scripts/ingest_osv.py --refresh

    # Add one or more new CVEs (appends skeleton entries; fill in ground_truth manually)
    python scripts/ingest_osv.py --ids CVE-2023-40267 CVE-2024-99999

    # Dry-run: print what would change without writing
    python scripts/ingest_osv.py --refresh --dry-run
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

OSV_API = "https://api.osv.dev/v1"
BENCHMARK_PATH = Path(__file__).parent.parent / "data" / "benchmark.json"
REQUEST_DELAY_S = 0.25  # be polite to the OSV API


def fetch_osv_vuln(cve_id: str, client: httpx.Client) -> dict[str, Any] | None:
    """Fetch a single vulnerability record from OSV by CVE ID."""
    url = f"{OSV_API}/vulns/{cve_id}"
    try:
        resp = client.get(url, timeout=15.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            print(f"  [warn] {cve_id}: not found in OSV", file=sys.stderr)
        else:
            print(f"  [error] {cve_id}: HTTP {e.response.status_code}", file=sys.stderr)
        return None
    except httpx.RequestError as e:
        print(f"  [error] {cve_id}: request failed — {e}", file=sys.stderr)
        return None


def _extract_pypi_affected(osv_record: dict) -> dict[str, str]:
    """Pull package name, vulnerable range, and patched version from an OSV record."""
    result: dict[str, str] = {}
    for affected in osv_record.get("affected", []):
        pkg = affected.get("package", {})
        if pkg.get("ecosystem", "").lower() != "pypi":
            continue
        result["package"] = pkg.get("name", "")
        result["ecosystem"] = "PyPI"

        ranges = affected.get("ranges", [])
        versions: list[str] = []
        fixed: list[str] = []
        for r in ranges:
            for event in r.get("events", []):
                if "introduced" in event and event["introduced"] != "0":
                    versions.append(f">={event['introduced']}")
                if "fixed" in event:
                    versions.append(f"<{event['fixed']}")
                    fixed.append(event["fixed"])

        result["vulnerable_version"] = ",".join(versions) if versions else "see OSV"
        result["patched_version"] = fixed[0] if fixed else "see OSV"
        break  # use the first PyPI entry
    return result


def _extract_severity(osv_record: dict) -> dict[str, Any]:
    """Extract CVSS severity and score from an OSV record."""
    for sev in osv_record.get("severity", []):
        if sev.get("type") == "CVSS_V3":
            # CVSS vector strings encode the base score after "CVSS:3.x/"
            # OSV also provides a numeric score in some records via database_specific
            try:
                score = float(
                    osv_record.get("database_specific", {}).get("cvss", {}).get("score", 0)
                )
            except (TypeError, ValueError):
                score = 0.0
            if score >= 9.0:
                label = "CRITICAL"
            elif score >= 7.0:
                label = "HIGH"
            elif score >= 4.0:
                label = "MEDIUM"
            elif score > 0:
                label = "LOW"
            else:
                label = "UNKNOWN"
            return {"severity": label, "cvss": score}
    return {"severity": "UNKNOWN", "cvss": 0.0}


def _find_osv_id(osv_record: dict) -> str:
    """Return the canonical OSV GHSA/OSV ID (not the CVE alias)."""
    osv_id = osv_record.get("id", "")
    # Some records use CVE IDs directly; prefer the GHSA alias when present
    for alias in osv_record.get("aliases", []):
        if alias.startswith("GHSA-"):
            return alias
    return osv_id


def normalize_osv_record(cve_id: str, osv_record: dict) -> dict[str, Any]:
    """Convert a raw OSV API response into the benchmark.json entry schema."""
    affected = _extract_pypi_affected(osv_record)
    severity = _extract_severity(osv_record)
    osv_id = _find_osv_id(osv_record)

    refs = osv_record.get("references", [])
    repo_url = next(
        (
            r["url"]
            for r in refs
            if "github.com" in r.get("url", "") and "/advisory/" not in r["url"]
        ),
        "",
    )

    return {
        "id": cve_id,
        "osv_id": osv_id,
        "package": affected.get("package", ""),
        "ecosystem": affected.get("ecosystem", "PyPI"),
        "vulnerable_version": affected.get("vulnerable_version", "see OSV"),
        "patched_version": affected.get("patched_version", "see OSV"),
        "vuln_type": "",          # must be set manually — OSV does not classify this
        "severity": severity["severity"],
        "cvss": severity["cvss"],
        "repo_url": repo_url,
        "description": osv_record.get("summary", ""),
        "ground_truth": "unverified",  # must be set manually after confirming a PoC exists
        "exploit_hint": "",            # must be set manually
    }


def load_benchmark() -> dict[str, Any]:
    if not BENCHMARK_PATH.exists():
        return {"version": "1.0", "description": "", "last_updated": "", "entries": []}
    return json.loads(BENCHMARK_PATH.read_text())


def save_benchmark(data: dict[str, Any]) -> None:
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_PATH.write_text(json.dumps(data, indent=2) + "\n")


def merge_entry(existing: dict, fetched: dict) -> dict:
    """
    Merge OSV-fetched fields into an existing benchmark entry.
    Manually curated fields are never overwritten.
    """
    preserved = {
        "vuln_type": existing.get("vuln_type", ""),
        "ground_truth": existing.get("ground_truth", "unverified"),
        "exploit_hint": existing.get("exploit_hint", ""),
        "oracle_path": existing.get("oracle_path", ""),
        "scaffold": existing.get("scaffold", {}),
    }
    return {key: value for key, value in {**fetched, **preserved}.items() if value != ""}


def ingest(ids: list[str], dry_run: bool) -> None:
    benchmark = load_benchmark()
    existing_by_id = {e["id"]: e for e in benchmark["entries"]}

    updated = 0
    added = 0

    with httpx.Client(headers={"User-Agent": "avva-ingest/1.0"}) as client:
        for cve_id in ids:
            print(f"Fetching {cve_id}...")
            osv_record = fetch_osv_vuln(cve_id, client)
            if osv_record is None:
                continue

            fetched = normalize_osv_record(cve_id, osv_record)

            if cve_id in existing_by_id:
                existing_by_id[cve_id] = merge_entry(existing_by_id[cve_id], fetched)
                print(f"  updated {cve_id}")
                updated += 1
            else:
                existing_by_id[cve_id] = fetched
                print(f"  added   {cve_id} (set vuln_type, ground_truth, exploit_hint manually)")
                added += 1

            time.sleep(REQUEST_DELAY_S)

    benchmark["entries"] = list(existing_by_id.values())
    benchmark["last_updated"] = time.strftime("%Y-%m-%d")

    print(f"\nDone. {updated} updated, {added} added.")

    if dry_run:
        print("\n[dry-run] Would write:")
        print(json.dumps(benchmark, indent=2))
    else:
        save_benchmark(benchmark)
        print(f"Saved → {BENCHMARK_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--refresh",
        action="store_true",
        help="Re-fetch OSV data for every entry in benchmark.json",
    )
    group.add_argument(
        "--ids",
        nargs="+",
        metavar="CVE_ID",
        help="Fetch specific CVE IDs (adds new entries or updates existing ones)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would change without writing benchmark.json",
    )
    args = parser.parse_args()

    if args.refresh:
        benchmark = load_benchmark()
        ids = [e["id"] for e in benchmark["entries"]]
        if not ids:
            print("benchmark.json has no entries to refresh.", file=sys.stderr)
            sys.exit(1)
    else:
        ids = args.ids

    ingest(ids, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
