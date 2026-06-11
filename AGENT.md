# AVVA — Automated Vulnerability Verification Agent

> **For AI agents and human contributors:** This file is the authoritative guide to the project. Read it in full before making any changes. It covers architecture, design decisions, what's implemented, what's not, and how to contribute correctly.

## Project Context

- **Course**: CSE 590 A — Systems for Machine Learning, Spring 2026  
- **Final deadline**: June 11, 2026 (code + 6-page workshop-style writeup)  
- **Repo**: https://github.com/kavyamaria/cs590-systems-for-ml-mini-project  

This is a team class project. The academic goal is to characterize and optimize an LLM-based agentic application at the systems level, specifically by measuring the latency reduction that vLLM's prefix caching provides during the agent's reflection loop. The agent itself (AVVA) is the vehicle for that measurement.

---

## What AVVA Does

AVVA receives a structured vulnerability report (a CVE record) and autonomously attempts to reproduce the vulnerability in a sandboxed environment. It outputs a **verdict**:

- `verified` — the agent produced a PoC that succeeds on the vulnerable package and fails on the patched package
- `unverified` — the agent exhausted its retry budget without successfully reproducing the bug
- `error` — an infrastructure failure prevented the run (Docker, network, etc.)

### Design Patterns Used

1. **Planning & Decomposition** — the agent breaks the task into discrete steps: analyze the vulnerability → plan the PoC approach → generate the exploit script → execute it
2. **Reflection / Self-Correction** — on execution failure, stdout/stderr from the container is fed back into the LLM, which revises its script and retries

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                      AVVA Harness                        │
│               scripts/run_avva.py  (CLI)                 │
└─────────────────────────┬────────────────────────────────┘
                          │ CVE record
          ┌───────────────▼────────────────────┐
          │          LangGraph Agent           │
          │        avva/agent/graph.py         │
          │                                   │
          │  [analyze] → [generate_poc]        │
          │      ↑              ↓              │
          │  [reflect]  ←  [execute]           │
          │      │                            │
          │  (max retries or diff-verified)    │
          │      ↓                            │
          │   [verdict]                       │
          └──────┬──────────────┬─────────────┘
                 │              │
   ┌─────────────▼───┐   ┌──────▼──────────────────────┐
   │   LLM Client    │   │      Docker Sandbox          │
   │  avva/llm/      │   │    avva/sandbox/             │
   │                 │   │                              │
   │ OpenAI-compat.  │   │  pull base image             │
   │ REST API        │   │  → optional git install/clone│
   │ (vLLM or any    │   │  → pip install deps          │
   │  compatible     │   │  → inject + exec PoC script  │
   │  backend)       │   │  → capture stdout/stderr     │
   └─────────────────┘   │  → rerun successes on patched│
                         │  → destroy containers        │
                         └──────────────────────────────┘
```

### LLM Backend Strategy

All inference goes through an **OpenAI-compatible REST API**. The client (`avva/llm/client.py`) reads backend, model, timeout, and generation-limit settings from environment variables:

| Variable | Dev value | Prod value |
|---|---|---|
| `AVVA_BASE_URL` | `https://api.openai.com/v1` | `http://<GCP_VM_IP>:8000/v1` |
| `AVVA_API_KEY` | `sk-...` | `EMPTY` (vLLM doesn't require a real key) |
| `AVVA_MODEL` | `gpt-4o` | `meta-llama/Llama-3.2-3B-Instruct`, `Qwen/Qwen2.5-Coder-7B-Instruct`, or `Qwen/Qwen3-30B-A3B` |
| `AVVA_STAGNATION_CHECK` | `true` | `true` |
| `AVVA_REFLECT_REGEN_ATTEMPTS` | `2` | `2` |
| `AVVA_LLM_TIMEOUT` | `120` | `120` |
| `AVVA_MAX_TOKENS` | `2048` | `2048` |
| `AVVA_REFLECT_FULL_HISTORY` | `2` | `2` |
| `AVVA_REFLECT_SCRIPT_CHARS` | `1600` | `1600` |
| `AVVA_REFLECT_TEXT_CHARS` | `1200` | `1200` |
| `AVVA_TEMPERATURE` | `0` | `0` |
 
**No code changes are needed to switch backends.** This is intentional — the agent logic and telemetry instrumentation are backend-agnostic.
 
### Target Deployment
 
- **Inference**: Llama 3.2 3B, Qwen2.5-Coder 7B, or experimental Qwen3-30B-A3B served by vLLM on a GCP Cloud TPU (v5e or v5p)
- **Harness + Docker**: GCP VM (CPU, e.g., n2-standard-8) in the same VPC as the TPU  
- **vLLM features under test**: PagedAttention, Automatic Prefix Caching (`--enable-prefix-caching`)

---

## Milestone Status

| # | Name | Status | Key Files Added |
|---|------|--------|-----------------|
| M1 | Project scaffold + CVE benchmark dataset | ✅ Done | `data/benchmark.json`, `scripts/ingest_osv.py`, `pyproject.toml` |
| M2 | Docker sandbox executor | ✅ Done | `avva/sandbox/executor.py`, `avva/telemetry.py` |
| M3 | LangGraph agent core | ✅ Done | `avva/agent/` (state, nodes, graph, prompts) |
| M4 | LLM backend integration + E2E test | ✅ Done | `avva/llm/client.py`, `scripts/run_avva.py` |
| M5 | Telemetry + vLLM deployment config | ✅ Done | `deploy/vllm_server.sh`, `deploy/tpu_setup.md`, `scripts/analyze_results.py` |
| M6 | Full benchmark run + analysis | ✅ Done | `notebooks/analysis.ipynb` (results/ populated at runtime) |

When updating this table, also update the corresponding memory file in the Claude memory system.

---

## Current Status & What To Do Next

**Current implementation status:** the harness, LangGraph agent, Docker sandbox, vLLM deployment scripts, telemetry export, timeout controls, deterministic LLM sampling, differential validation, and benchmark preflight validation are implemented. What remains operationally is running validated baseline and optimized benchmark conditions on the harness/TPU setup and writing the paper from the resulting telemetry.

**Infra state (2026-05-30)**: TPU VM `avva-tpu` (v5litepod-1, us-west1-c) and harness VM (`avva-harness`) are up. vLLM server running `meta-llama/Llama-3.2-3B-Instruct` at MAX_MODEL_LEN=8192.

**Model situation**: vllm-tpu 0.10.1.1's Pallas kernel requires `head_dim=128`; all Gemma models use `head_dim=256` → blocked in this setup. Llama 3.2 3B is the one-chip default. Qwen2.5-Coder 7B is available through `deploy/vllm_server.sh --model qwen-coder-7b` and should be run on `v5litepod-4` / `TP_SIZE=4`. Qwen3-30B-A3B is available through `--model qwen3-30b-a3b`; use `v5litepod-4` / `TP_SIZE=4` and start with `MAX_MODEL_LEN=4096`.

**Benchmark status:** `data/benchmark.json` contains 30 Python package CVEs with ground-truth labels, import hints, version constraints, exploit hints, and structured scaffold fields. The expanded set should be treated as a candidate benchmark until `scripts/validate_benchmark.py --require-scaffolds` confirms package/runtime compatibility, scaffold completeness, and any checked-in oracle scripts. A given run may still produce `unverified` if the model fails to generate a valid PoC within the retry budget. Successful PoCs are differentially checked against the patched package version to reduce false positives.

**CVE verification notes (benchmark metadata):**
| CVE | Package | Status | Notes |
|-----|---------|--------|-------|
| CVE-2023-40267 | gitpython | verified ground truth | Use unsafe non-multi `upload_pack` option without `allow_unsafe_options`; explicit `ext::` protocol opt-in is not differential |
| CVE-2023-32681 | requests | verified ground truth | Proxy credential leak; needs local proxy/target setup |
| CVE-2023-45803 | urllib3 | verified ground truth | Threading mock redirect server; only urllib3 installed |
| CVE-2024-22195 | Jinja2 | verified ground truth | `xmlattr` key with a space; pass dict via `render(data=...)` |
| CVE-2024-34064 | Jinja2 | verified ground truth | Must use xmlattr keys containing `/`, `>`, or `=`; whitespace belongs to the earlier 3.1.3 fix |
| CVE-2024-3651 | idna | verified ground truth | DoS/timing style CVE; needs careful artifact evidence |
| CVE-2024-27306 | aiohttp | verified ground truth | Static file directory index XSS with `show_index=True`; evidence is raw HTML filename in generated index |

**Key bug fixes applied**:
- `avva/agent/nodes.py`: `_strip_code_fences()` postprocessor on `generate_poc` and `reflect` nodes — Llama 3.2 3B wraps output in backtick fences despite instructions, causing SyntaxError
- `avva/sandbox/executor.py`: Added `stdout`, `stderr`, `poc_script` to `sandbox_exec_complete` telemetry event (previously missing, made debugging impossible)
- `data/benchmark.json`: Fixed urllib3 version constraint, updated all exploit hints with correct API usage
- `data/benchmark.json` and `data/oracles/`: Added structured non-oracle scaffolds for every CVE and checked-in local oracle PoCs for concrete core repros. Oracles are used by preflight validation only; the model sees scaffold fields, not oracle code.
- `avva/sandbox/executor.py` and `avva/agent/nodes.py`: Added differential validation. Candidate successes are rerun against `patched_version`; if the patched run also succeeds, the attempt is rejected and reflected on.
- `avva/llm/client.py`: Added `AVVA_LLM_TIMEOUT` and `AVVA_MAX_TOKENS` so vLLM streaming calls cannot hang indefinitely.
- `avva/agent/prompts.py`: Reflection context is bounded with `AVVA_REFLECT_FULL_HISTORY`, `AVVA_REFLECT_SCRIPT_CHARS`, and `AVVA_REFLECT_TEXT_CHARS` so later retry turns fit 4096/8192-token vLLM deployments.
- `avva/agent/nodes.py` and `avva/agent/prompts.py`: Added anti-stagnation feedback. Exact duplicate PoCs are skipped before sandbox execution and reflected on with patched-run evidence when available.
- `avva/sandbox/executor.py`: Added provisioning command timeouts and fixed Docker exec timeout handling so timed-out PoCs do not block the harness process.
- `scripts/analyze_results.py`: CSV export now includes full PoC/output evidence, package info, artifact lines, and patched-run differential telemetry.
- `scripts/server_metrics.py`: Added optional vLLM `/metrics` snapshot collection so benchmark runs include server-side throughput, queue, cache, and latency counters.

### Immediate next actions (in order)

1. **Run the full baseline benchmark** (no prefix caching):
   ```bash
   # TPU VM should already be running: HF_TOKEN=<token> bash deploy/vllm_server.sh baseline
   # On the harness VM:
   python scripts/run_avva.py --benchmark data/benchmark.json --output results/baseline_final
   ```

2. **Run the optimized benchmark** (prefix caching — the core experiment):
   ```bash
   # On the TPU VM — stop the baseline server (Ctrl-C), then:
   HF_TOKEN=<token> bash deploy/vllm_server.sh optimized

   # On the harness VM:
   python scripts/run_avva.py --benchmark data/benchmark.json --output results/optimized
   ```

3. **Export telemetry to CSVs** (`run_avva.py` also exports a CSV automatically at the end of a run):
   ```bash
   python scripts/analyze_results.py --results results/baseline_final --label baseline  --csv results/baseline.csv
   python scripts/analyze_results.py --results results/optimized    --label optimized --csv results/optimized.csv
   ```

4. **Generate paper figures** — open `notebooks/analysis.ipynb` and run all cells.

5. **Write the paper** — 6-page double-column workshop writeup, due June 11 2026. Note in paper: (a) Llama 3.2 3B substituted for Gemma 4 E4B due to vllm-tpu packaging constraints; (b) exploit hints provide package-specific API guidance, agent generates and iteratively refines exploit logic; (c) aiohttp CVE excluded from verified set.

---

## Directory Structure

```
avva/                        Main Python package
├── __init__.py
├── agent/                   LangGraph state machine (added in M3)
│   ├── graph.py             Graph definition: nodes, edges, conditional routing
│   ├── nodes.py             Node factory functions + LLMClient Protocol + route_after_execute
│   ├── prompts.py           Multi-turn message builders for each node
│   └── state.py             AgentState TypedDict, VulnReport, HistoryEntry, Verdict, initial_state()
├── llm/                     LLM client abstraction (added in M4)
│   └── client.py            Streaming OpenAI-compatible client; returns (text, ttft_s)
├── sandbox/                 Docker executor (added in M2)
│   └── executor.py          Full container lifecycle: pull → clone → exec → destroy
└── telemetry.py             Structured JSON event emitter (added in M2)

data/
├── benchmark.json           Curated CVE test cases with ground truth labels
└── oracles/                 Local validation-only PoCs for selected CVEs

scripts/
├── ingest_osv.py            Fetch + normalize CVE records from OSV API
├── run_avva.py              CLI entrypoint (added in M4)
├── analyze_results.py       Parse JSONL telemetry → latency tables (added in M5)
└── server_metrics.py        Poll vLLM /metrics snapshots during benchmark runs

deploy/
├── vllm_server.sh           Launch vLLM on GCP VM (added in M5)
└── tpu_setup.md             Cloud TPU provisioning guide (added in M5)

results/                     Gitignored; populated during benchmark runs
notebooks/
└── analysis.ipynb           Latency breakdown charts for the paper (added in M6)
```

---

## Key Abstractions

### `AgentState` (added in M3: `avva/agent/state.py`)

The dict passed between all LangGraph nodes. Every node receives the full state and returns a partial dict of fields it modified.

```python
class AgentState(TypedDict):
    vuln_report: VulnReport        # Input CVE record from benchmark.json
    analysis: str                  # LLM's analysis of the vulnerability
    poc_script: str                # Current PoC script (Python)
    execution_result: SandboxResult | None
    history: list[HistoryEntry]    # (poc_script, SandboxResult) for each past turn
    iteration: int                 # 0-indexed retry count
    max_iterations: int            # Retry budget (default: 5, from AVVA_MAX_RETRIES)
    verdict: Verdict | None        # "verified" | "unverified" | "error"
    ttft_log: list[float]          # TTFT in seconds, one per LLM call
```

### `SandboxResult` (M2: `avva/sandbox/executor.py`)

```python
@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    provisioning_time_ms: float    # pull image + pip install + optional git clone
    execution_time_ms: float       # PoC script execution only
    setup_error: str = ""          # non-empty if provisioning failed before execution
    package_info: str = ""         # pip show output
    validation_artifact: str = ""  # AVVA_ARTIFACT lines from stdout
    differential_checked: bool = False
    differential_passed: bool = False
    differential_error: str = ""
    patched_package_spec: str = ""
    patched_result: SandboxResult | None = None

    @property
    def poc_succeeded(self) -> bool: ...

    @property
    def succeeded(self) -> bool:   # True only when PoC succeeds and differential validation passes if checked
```

### `LLMClient` Protocol (M3: `avva/agent/nodes.py`) + implementation (M4: `avva/llm/client.py`)

```python
# Protocol — any object with this method satisfies it (useful for mocking in tests)
class LLMClient(Protocol):
    def complete(self, messages: list[dict]) -> tuple[str, float]:
        """Returns (response_text, ttft_seconds). Implementation always streams."""

# Concrete implementation
class OpenAIClient:          # in avva/llm/client.py
    @classmethod
    def from_env(cls) -> "OpenAIClient": ...   # reads AVVA_BASE_URL / API_KEY / MODEL
    def complete(self, messages: list[dict]) -> tuple[str, float]: ...
```

### Node contract (M3: `avva/agent/nodes.py`)

Nodes are returned by **factory functions** that inject the `llm` and `telemetry`
dependencies via closure. The returned callable has the LangGraph-expected signature:

```python
# Factory (how you create a node)
def make_analyze_node(llm: LLMClient, telemetry: Telemetry | None = None):
    def analyze(state: AgentState) -> dict:
        # Read from state, call llm, return only changed fields
        return {"analysis": response, "ttft_log": [ttft_s]}
    return analyze

# Wiring (in graph.py)
workflow.add_node("analyze", make_analyze_node(llm, telemetry))
```

LangGraph merges the returned dict into the state; fields not returned are unchanged.
Fields with `Annotated[list, operator.add]` (i.e. `history`, `ttft_log`) are
**concatenated**, not replaced — so return a single-element list to append one item.

---

## Telemetry Design (M5)

Every significant event emits one JSON line to `results/run_<id>.jsonl`.
The actual events emitted (with their fields) are:

```json
{"event": "run_start",                   "cve_id": "CVE-2023-40267", "max_iterations": 5, "ts": ...}
{"event": "llm_call_start",              "node": "analyze",      "iteration": 0, "n_messages": 2,  "ts": ...}
{"event": "llm_call_complete",           "node": "analyze",      "iteration": 0, "ttft_s": 1.2, "generation_time_s": 4.1, "ts": ...}
{"event": "llm_call_start",              "node": "generate_poc", "iteration": 0, "n_messages": 4,  "ts": ...}
{"event": "llm_call_complete",           "node": "generate_poc", "iteration": 0, "ttft_s": 0.9, "generation_time_s": 3.8, "ts": ...}
{"event": "sandbox_provision_complete",  "cve_id": "CVE-2023-40267", "iteration": 0, "provisioning_ms": 8200, "ts": ...}
{"event": "sandbox_exec_complete",       "cve_id": "CVE-2023-40267", "iteration": 0, "exit_code": 1, "timed_out": false, "execution_ms": 340, "setup_error": null, "poc_succeeded": false, "sandbox_succeeded": false, "stdout": "...", "stderr": "...", "poc_script": "...", "ts": ...}
{"event": "llm_call_start",              "node": "reflect",      "iteration": 1, "n_messages": 6,  "ts": ...}
{"event": "llm_call_complete",           "node": "reflect",      "iteration": 1, "ttft_s": 0.3, "generation_time_s": 3.2, "ts": ...}
{"event": "sandbox_provision_complete",  "cve_id": "CVE-2023-40267", "iteration": 1, "provisioning_ms": 7900, "ts": ...}
{"event": "sandbox_exec_complete",       "cve_id": "CVE-2023-40267", "iteration": 1, "exit_code": 0, "timed_out": false, "execution_ms": 280, "setup_error": null, "poc_succeeded": true, "sandbox_succeeded": true, "differential_checked": true, "differential_passed": true, "patched_package_spec": "gitpython==3.1.32", "patched_poc_succeeded": false, "ts": ...}
{"event": "verdict",                     "cve_id": "CVE-2023-40267", "verdict": "verified", "e2e_latency_s": 47.3, "ts": ...}
```

Note: `ttft_s` at `iteration: 1` (the reflect call) is the metric to watch — it should be
significantly lower with prefix caching because the static prefix is already in the KV cache.

The key measurement is **TTFT per turn**. With prefix caching, turns 2+ should show dramatically lower TTFT because the system prompt + vuln report + analysis (the static prefix shared across all reflection iterations) are already in the KV cache. Sandbox timing includes vulnerable runs and, when a candidate succeeds, the patched differential run.

For vLLM-backed runs, `scripts/run_avva.py` also writes raw Prometheus
snapshots to `results/<condition>/server_metrics/` by default. The directory
contains `metadata.json`, `metrics_index.jsonl`, and timestamped `.prom` files
capturing server-side counters exported by vLLM.

---

## Systems Experiment Plan

We run the full benchmark twice:

1. **Baseline**: `bash deploy/vllm_server.sh baseline` (no prefix caching)
2. **Optimized**: `bash deploy/vllm_server.sh optimized` (with `--enable-prefix-caching`)

For each run, we record per-turn TTFT, context token count, and E2E latency. Expected result: turns 2+ in the optimized run show significant TTFT reduction proportional to the static prefix length, while turn 1 TTFT is identical (cold cache).

See `deploy/vllm_server.sh` for exact launch commands and `scripts/analyze_results.py` for analysis.

---

## Benchmark Dataset (`data/benchmark.json`)

7 curated Python package CVEs, spanning several vulnerability classes:

| CVE | Package | Type | Severity |
|-----|---------|------|----------|
| CVE-2023-40267 | gitpython | command injection / RCE | Critical |
| CVE-2023-32681 | requests | credential leak | Medium |
| CVE-2023-45803 | urllib3 | info disclosure | Medium |
| CVE-2024-22195 | Jinja2 | XSS | Medium |
| CVE-2024-34064 | Jinja2 | XSS | Medium |
| CVE-2024-3651 | idna | DoS / ReDoS | Medium |
| CVE-2024-27306 | aiohttp | static index XSS | Medium |

**Ground truth**: all 7 have publicly available PoCs. The agent's task is to independently rediscover and execute these PoCs. A generated PoC must pass differential validation to be counted as `verified`.

To refresh OSV metadata:
```bash
python scripts/ingest_osv.py --refresh
```

To add a new entry:
```bash
python scripts/ingest_osv.py --ids CVE-XXXX-XXXXX
# Then manually set "ground_truth" and "exploit_hint" fields in benchmark.json
```

---

## Environment Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/kavyamaria/cs590-systems-for-ml-mini-project.git
cd cs590-systems-for-ml-mini-project

# 2. Create a Python 3.11+ virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -e ".[dev]"         # core + dev tools
pip install -e ".[dev,notebook]"  # also installs pandas/matplotlib for the notebook

# 4. Configure environment
cp .env.example .env
# Edit .env: set AVVA_BASE_URL, AVVA_API_KEY, AVVA_MODEL
# Recommended benchmark defaults:
# AVVA_MAX_RETRIES=5
# AVVA_DIFFERENTIAL_VALIDATION=true
# AVVA_LLM_TIMEOUT=120
# AVVA_MAX_TOKENS=2048
# AVVA_TEMPERATURE=0
# AVVA_SANDBOX_TIMEOUT=60
# AVVA_SANDBOX_PROVISION_TIMEOUT=180

# 5. Verify Docker is running (M2+)
docker info

# 6. Run a single CVE (M4+)
python scripts/run_avva.py --cve CVE-2023-40267
```

---

## Contributing Guidelines

### For LLM agents

- Always read `AGENT.md` (this file) before making changes.
- Check the **Milestone Status** table to understand what's implemented and what's not. Do not reference code from unimplemented milestones.
- Each node in `avva/agent/nodes.py` must have a corresponding prompt template in `avva/agent/prompts.py`.
- All telemetry events must be emitted via `avva/telemetry.py` — never write raw `print()` statements for structured data.
- Do not add error handling for cases that cannot happen in practice. Trust pydantic validation at the boundaries.
- No code comments unless the *why* is non-obvious. Function names and type annotations are the documentation.

### For human contributors

- Follow the node contract described in **Key Abstractions** above.
- Run `ruff check avva/ scripts/` before committing.
- Milestone commits should be tagged: `git tag m<N>` after each milestone PR merges.
- Results in `results/` are gitignored. Share them via the project Google Drive if needed.
- If you're adding a new CVE, make sure it has a publicly available PoC — the benchmark ground truth must be independently verifiable.
