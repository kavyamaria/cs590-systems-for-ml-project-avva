# AVVA System Design

**Automated Vulnerability Verification Agent**  
CSE 590A — Systems for Machine Learning, Spring 2026

---

## 1. Overview

AVVA is an agentic application that autonomously attempts to reproduce software vulnerabilities (CVEs) by generating and iteratively refining Python exploit scripts. It runs each script inside an isolated Docker container and uses the execution result to guide further attempts. Candidate successes are differentially validated by rerunning the same PoC against the patched package version; a PoC only counts as verified if it succeeds on the vulnerable version and fails on the patched version.

The system has two goals:
1. **Verify CVEs** — produce a `verified` / `unverified` / `error` verdict for each vulnerability report
2. **Measure prefix caching latency** — quantify how much vLLM's Automatic Prefix Caching reduces TTFT (Time to First Token) across multi-turn LLM inference

---

## 2. Deployment Architecture

Two GCP machines in the same VPC:

```
Harness VM (n2-standard-8)                    TPU VM (v5litepod-1 or -4)
┌─────────────────────────────┐               ┌──────────────────────┐
│  run_avva.py  (CLI)         │  HTTP/REST    │  vLLM server          │
│  LangGraph Agent            │──────────────▶│  Llama 3B / Qwen 7B   │
│                             │               │  / Qwen3 30B-A3B      │
│  Docker Sandbox Executor    │  port 8000    │  PagedAttention        │
│  Differential Validator     │               │                        │
│  Telemetry (JSONL)          │               │  Prefix Caching        │
└─────────────────────────────┘               └──────────────────────┘
```

- **TPU VM** runs the vLLM inference server, exposing an OpenAI-compatible REST API on port 8000.
- **Harness VM** runs the Python agent, executes Docker containers, and writes telemetry logs.
- The two machines communicate over the internal VPC IP — no public internet exposure needed for inference.

---

## 3. The Agent Loop

The core agent is a LangGraph state machine with five nodes:

```
analyze → generate_poc → execute ──(verified or budget exhausted)──▶ finalize
                             ▲                                          
                         reflect ◀──────────(failed or diff rejected)──┘
```

Each run starts with a CVE record and ends with a verdict. The loop allows one initial PoC execution plus up to `AVVA_MAX_RETRIES` (default 5) reflection turns before giving up.

### Node Descriptions

#### `analyze`
Makes one LLM call. The model reads the CVE report and exploit hint and produces a short technical analysis (3–5 sentences) identifying:
- The vulnerable function or API entry point
- What attacker-controlled input triggers the bug
- The observable side effect that confirms exploitation
- Any required preconditions

The analysis is stored in state and **never re-requested** — it becomes part of the static prefix for all subsequent turns, which is the key mechanism enabling prefix cache reuse.

- **Input:** `vuln_report` (CVE metadata + exploit hint)
- **Output:** `analysis` (plain text)
- **LLM calls:** 1

#### `generate_poc`
Makes one LLM call. The model writes a self-contained Python script that:
- Imports the vulnerable package (already installed at the vulnerable version)
- Exercises the vulnerable code path
- Prints `VULNERABILITY TRIGGERED: <reason>` and calls `sys.exit(0)` on success
- Prints `AVVA_ARTIFACT: <concrete observed evidence>` on success
- Prints `NOT TRIGGERED: <reason>` and calls `sys.exit(1)` on failure

Markdown code fences (` ```python ``` `) are stripped from the response before storing, because the 3B Llama model frequently wraps output in fences despite prompt instructions.

- **Input:** `analysis` from previous node
- **Output:** `poc_script` (Python source, fences stripped)
- **LLM calls:** 1

#### `execute`
Runs `poc_script` in an isolated Docker container. Full lifecycle:
1. Start the configured sandbox image, normally `python:3.11-slim`, with 512 MB memory limit
2. Inject `poc.py` via Docker archive API and run `python -m py_compile /poc.py`
3. `pip install` the vulnerable package at the specified version (e.g., `gitpython<3.1.32`)
4. Capture package evidence with `python -m pip show <package>`
5. Import the configured target module (`import_name`, or a package-name-derived default)
6. Capture bounded package introspection (`dir()` and simple callable signatures)
7. If the CVE needs the git CLI: `apt-get install git`
8. If the CVE needs source access: `git clone --depth 1 <repo_url> /repo`
9. Run `python /poc.py` with a hard timeout (default 60s)
10. Capture stdout, stderr, exit code, timing, success marker, and artifact lines
11. Destroy the container unconditionally

If the vulnerable run appears to succeed, `execute` reruns the same PoC in a fresh container with the patched package version from `patched_version`. The candidate is accepted only when the vulnerable run succeeds and the patched run does not.

Each execution produces a structured progress score used by reflection:

| Score | Meaning |
|-------|---------|
| 0 | Generated script failed Python syntax check |
| 1 | Package provisioning/import failed |
| 2 | Exploit ran but failed or crashed |
| 3 | Script exited cleanly but did not print the required success marker |
| 4 | Vulnerable package success candidate, but differential validation has not passed |
| 5 | Vulnerable package succeeds and patched package fails |

Before launching Docker, `execute` also runs a stagnation check. If the newly
generated PoC is text-identical to a previous failed attempt, AVVA records a
`stagnation_check` failure, skips sandbox execution, and routes directly back to
reflection with explicit feedback to make a substantive code change. This keeps
the model from spending the retry budget rerunning the same script.

Appends a `HistoryEntry` to state and increments `iteration`. Makes no LLM calls.

- **Input:** `poc_script`, `vuln_report` (for package spec and repo URL)
- **Output:** `execution_result`, one `history` entry appended, `iteration` incremented
- **LLM calls:** 0

#### `route_after_execute` (conditional edge, not a node)
Decides what happens next:
- vulnerable run passes and patched run fails differential validation → **finalize**
- retry budget exhausted (`iteration - 1 >= max_iterations`) → **finalize**
- Otherwise → **reflect**

#### `reflect`
Makes an LLM call with the stable conversation prefix plus bounded failure history. The model sees recent previous PoC scripts, progress score, failure stage, feedback summary, import check result, bounded package introspection, stdout, stderr, setup error, patched-run evidence, and differential-validation failure reason when present. Stagnation entries are included as feedback-only rather than repeated as assistant code, so skipped duplicate scripts do not reinforce the next generation. Fences are stripped as with `generate_poc`.

If the model returns a script identical to an earlier failed attempt, `reflect` retries generation immediately up to `AVVA_REFLECT_REGEN_ATTEMPTS` times before returning to `execute`. This avoids burning a full agent iteration on duplicate code.

This is where prefix caching has its largest effect — the static prefix (system + analyze exchange + generate_poc prompt) is identical to all previous turns.

- **Input:** bounded `history` (summaries plus recent scripts/outputs)
- **Output:** `poc_script` (revised Python script)
- **LLM calls:** 1 per reflection turn, plus duplicate-regeneration retries when needed

#### `finalize`
Determines the final verdict. No LLM call.

| Condition | Verdict |
|-----------|---------|
| Vulnerable run succeeds and differential validation passes | `verified` |
| `setup_error` set and `iteration <= 1` | `error` |
| All retries exhausted without a validated PoC | `unverified` |

---

## 4. Agent State

LangGraph passes a single typed dict (`AgentState`) between all nodes. Every node receives the full state and returns only the fields it changed. Fields annotated with `operator.add` are lists that LangGraph concatenates automatically.

```python
class AgentState(TypedDict):
    # Input — never modified
    vuln_report: VulnReport

    # LLM outputs — replaced each turn
    analysis: str        # set once by analyze, read by all subsequent nodes
    poc_script: str      # overwritten by generate_poc and each reflect

    # Most recent sandbox result — replaced each turn
    execution_result: SandboxResult | None

    # Accumulated lists — LangGraph concatenates via operator.add
    history:  Annotated[list[HistoryEntry], operator.add]  # one entry per execution
    ttft_log: Annotated[list[float], operator.add]         # one TTFT per LLM call

    # Loop control
    iteration: int       # incremented by execute
    max_iterations: int  # retry budget

    # Terminal
    verdict: Verdict | None   # "verified" | "unverified" | "error"
```

A `HistoryEntry` contains: `iteration`, `poc_script`, `exit_code`, `stdout`, `stderr`, `timed_out`, `setup_error`, `differential_checked`, `differential_passed`, and `differential_error`. This is what the reflect node uses to reconstruct the conversation.

---

## 5. Prompt Design and Prefix Caching Strategy

The prompt structure is the most important systems design decision in AVVA. It is specifically crafted to maximize the length of the **shared static prefix** across all LLM calls, which directly determines how much KV cache can be reused.

### 5.1 Message Structure Per Turn

Every LLM call sends the full conversation as a message list, not a continuation. This is required for prefix caching to work — vLLM caches by hashing message prefixes.

```
Turn 1 (analyze):
  [system]
  [user: analyze_prompt + CVE report]

Turn 2 (generate_poc):
  [system]
  [user: analyze_prompt + CVE report]     ← identical to turn 1
  [asst: analysis]                         ← identical to turn 1 response
  [user: generate_poc_prompt]

Turn 3 (reflect):
  [system]
  [user: analyze_prompt + CVE report]     ← identical
  [asst: analysis]                         ← identical
  [user: generate_poc_prompt]              ← identical
  [asst: poc_script_1]                     ← new
  [user: reflect_prompt_1]                 ← new

Turn 4 (reflect):
  [system]
  [user: analyze_prompt + CVE report]     ← identical
  [asst: analysis]                         ← identical
  [user: generate_poc_prompt]              ← identical
  [asst: poc_script_1]                     ← identical to turn 3
  [user: reflect_prompt_1]                 ← identical to turn 3
  [asst: poc_script_2]                     ← new
  [user: reflect_prompt_2]                 ← new

Later reflection turns:
  [system]
  [user: analyze_prompt + CVE report]      ← identical
  [asst: analysis]                         ← identical
  [user: generate_poc_prompt]              ← identical
  [user: compact summary of older failures]
  [asst/user turns for the most recent N failures]
```

The **static prefix** (system + analyze + analysis + generate_poc prompt) is identical from turn 2 onward for a given CVE. With prefix caching enabled, vLLM hashes this prefix and serves the KV cache entries rather than recomputing them. Reflection history is bounded so prompts do not exceed finite model contexts: older failures are compactly summarized, while the most recent `AVVA_REFLECT_FULL_HISTORY` attempts include truncated PoC/output detail. This trades some long-prefix reuse for robustness on 4096- and 8192-token vLLM deployments.

### 5.2 System Prompt

Fixed across all runs and all CVEs. Instructs the model to:
- Target only the specified package and version
- Not call `pip` inside the script (package is pre-installed)
- Print `VULNERABILITY TRIGGERED: <reason>`, `AVVA_ARTIFACT: <concrete observed evidence>`, and `sys.exit(0)` on success
- Print `NOT TRIGGERED: <reason>` and `sys.exit(1)` on failure
- Keep scripts minimal

### 5.3 Exploit Hints And Scaffolds

Each CVE entry includes an `exploit_hint` plus an optional structured
`scaffold` object passed in the analyze user message. The scaffold breaks the
task into fields the model can act on without exposing a full oracle script:

- `vulnerable_api`: exact package function, class, or request path to exercise
- `trigger`: attacker-controlled input or call sequence
- `expected_artifact`: concrete evidence required before printing the success marker
- `patched_behavior`: expected behavior when rerun against the fixed package version
- `constraints`: package-specific guardrails such as local-only networking, timeout protection, or required standard-library helpers

The model never receives `oracle_path` or oracle source code. Checked-in oracle
scripts are only used by `scripts/validate_benchmark.py` to confirm that a CVE
is locally reproducible before spending TPU time.

---

## 6. LLM Client

`avva/llm/client.py` is a thin wrapper around the OpenAI Python SDK. It communicates with any OpenAI-compatible REST API with no code changes required — both OpenAI (for development) and vLLM (for the experiment).

### Configuration

| Variable | Dev Value | Experiment Value |
|----------|-----------|-----------------|
| `AVVA_BASE_URL` | `https://api.openai.com/v1` | `http://<TPU_VM_IP>:8000/v1` |
| `AVVA_API_KEY` | `sk-...` (real key) | `EMPTY` (vLLM doesn't validate) |
| `AVVA_MODEL` | `gpt-4o` | `meta-llama/Llama-3.2-3B-Instruct`, `Qwen/Qwen2.5-Coder-7B-Instruct`, or `Qwen/Qwen3-30B-A3B` |
| `AVVA_LLM_TIMEOUT` | `120` | `120` |
| `AVVA_MAX_TOKENS` | `2048` | `2048` |
| `AVVA_REFLECT_FULL_HISTORY` | `2` | `2` |
| `AVVA_REFLECT_SCRIPT_CHARS` | `1600` | `1600` |
| `AVVA_REFLECT_TEXT_CHARS` | `1200` | `1200` |
| `AVVA_TEMPERATURE` | `0` | `0` |

### TTFT Measurement

All completions are **streamed**. The client records wall-clock time from request start to the first non-empty content chunk. This is TTFT — the primary latency metric.

```python
t_start = time.monotonic()
stream = client.chat.completions.create(..., stream=True)
for chunk in stream:
    if chunk has content:
        ttft_s = time.monotonic() - t_start   # recorded once, on first chunk
        accumulate chunk
return (full_text, ttft_s)
```

The node passes `ttft_s` to telemetry and appends it to `state["ttft_log"]`.

---

## 7. Docker Sandbox Executor

`avva/sandbox/executor.py` manages the full container lifecycle. Every PoC runs in a fresh container; nothing persists between attempts.

### Container Lifecycle

```
docker run python:3.11-slim sleep infinity
  → put_archive(poc.py → /poc.py)
  → exec python -m py_compile /poc.py
  → pip install "<package><version_constraint>"
  → pip show <package>
  → import target module and capture package introspection
  → [if requires_git or repo clone needed] apt-get install git
  → [if requires_repo_clone] git clone --depth 1 <repo_url> /repo
  → exec python /poc.py  [with timeout]
  → capture (exit_code, stdout, stderr, markers, artifacts, progress score)
  → docker rm --force
  → [if vulnerable run succeeds] repeat in fresh container with patched version
```

### SandboxResult Fields

| Field | Description |
|-------|-------------|
| `exit_code` | Script exit code. `0` = success, `1` = failure, `-1` = setup error or timeout |
| `stdout` | Full stdout from the PoC |
| `stderr` | Full stderr from the PoC |
| `timed_out` | True if the script exceeded `AVVA_SANDBOX_TIMEOUT` |
| `provisioning_time_ms` | Time for pull + pip install + optional git install/clone |
| `execution_time_ms` | Time for `python /poc.py` only |
| `setup_error` | Non-empty if pip install, git install, or git clone failed before execution |
| `package_info` | `pip show <package>` output from the tested container |
| `import_info` | Result of importing the target module before running the PoC |
| `introspection_info` | Bounded module attributes/signatures used as reflection feedback |
| `validation_artifact` | Lines from stdout beginning with `AVVA_ARTIFACT:` |
| `failure_stage` | Stage where the latest attempt failed (`syntax_check`, `import_check`, `provision`, `exploit_run`, `differential_run`) |
| `progress_score` | Numeric hill-climbing score from 0 to 5 |
| `feedback_summary` | Short machine-readable diagnosis for the reflection prompt |
| `poc_succeeded` | True when the vulnerable run exits 0, has no timeout/setup error, and prints the success marker |
| `differential_checked` | True if a patched-version run was attempted |
| `differential_passed` | True if the patched-version run did not also satisfy the PoC success condition |
| `differential_error` | Explanation when differential validation rejects or cannot validate a candidate |
| `patched_package_spec` | Package spec used for the patched comparison, e.g. `Jinja2==3.1.4` |
| `patched_result` | Nested `SandboxResult` for the patched comparison |

`SandboxResult.poc_succeeded` is `True` only when `exit_code == 0`,
`timed_out == False`, `setup_error` is empty, and stdout contains
`VULNERABILITY TRIGGERED`. `SandboxResult.succeeded` additionally requires
differential validation to pass when it was run. This prevents false positives
where a generated PoC prints the success marker unconditionally or demonstrates
behavior that is still present in the patched package.

### Error Handling

Setup errors are surfaced as `SandboxResult.setup_error` rather than raised. This lets the agent treat infrastructure failures as a failed attempt and feed the error to the reflect node for diagnosis. Provisioning commands have an independent timeout (`AVVA_SANDBOX_PROVISION_TIMEOUT`, default 180s) and PoC execution has its own timeout (`AVVA_SANDBOX_TIMEOUT`, default 60s).

---

## 8. Telemetry

Every significant event is written as a single JSON line to `results/run_<CVE>_<timestamp>.jsonl`. This newline-delimited JSON (JSONL) format allows `scripts/analyze_results.py` to reconstruct the complete timing breakdown for any run.

### Events

| Event | Key Fields |
|-------|-----------|
| `run_start` | `cve_id`, `max_iterations` |
| `llm_call_start` | `node`, `iteration`, `n_messages` |
| `llm_call_complete` | `node`, `iteration`, `ttft_s`, `generation_time_s` |
| `sandbox_provision_complete` | `cve_id`, `iteration`, `provisioning_ms` |
| `sandbox_exec_complete` | `cve_id`, `iteration`, vulnerable run result fields, full `stdout`, full `stderr`, `poc_script`, package evidence, success/artifact fields, and patched-run differential fields |
| `verdict` | `cve_id`, `verdict`, `e2e_latency_s` |

The flattened CSV generated by `scripts/analyze_results.py` contains one row per LLM call and attaches sandbox data to PoC-producing turns. It includes vulnerable-run fields (`exit_code`, `execution_ms`, `provisioning_ms`, `poc_succeeded`, `sandbox_succeeded`, `package_info`, `import_info`, `introspection_info`, `failure_stage`, `progress_score`, `feedback_summary`, `validation_artifact`, `stdout`, `stderr`, `poc_script`) plus patched-run fields (`patched_package_spec`, `patched_exit_code`, `patched_poc_succeeded`, `patched_stdout`, `patched_stderr`, `patched_package_info`, patched progress/feedback fields, patched timing, and differential pass/fail state).

### Server Metrics Snapshots

When the backend is a non-OpenAI endpoint, `scripts/run_avva.py` can also poll
the vLLM Prometheus endpoint during the run. The harness derives the endpoint
from `AVVA_BASE_URL` by replacing the path with `/metrics`, unless
`AVVA_SERVER_METRICS_URL` is set explicitly. Snapshots are written under the
run directory:

```
results/<condition>/server_metrics/
  metadata.json
  metrics_index.jsonl
  metrics_000001_<timestamp>.prom
  metrics_000002_<timestamp>.prom
  ...
```

Each `.prom` file is the raw server-side metrics payload from vLLM. The index
records snapshot time, byte count, file path, and collection errors. These
snapshots are intentionally kept separate from per-CVE JSONL telemetry because
they describe shared inference-server state across the whole benchmark
condition, including request queues, cache usage, token throughput, and any
vLLM-exported latency counters.

### TTFT Log

The agent state accumulates all TTFT readings in `ttft_log`. For a run with N reflection turns:

```
ttft_log[0]  = TTFT for analyze call
ttft_log[1]  = TTFT for generate_poc call
ttft_log[2]  = TTFT for reflect turn 1   ← key metric
ttft_log[3]  = TTFT for reflect turn 2   ← key metric
...
```

The comparison between baseline and optimized conditions focuses on `ttft_log[2:]`.

---

## 9. The Prefix Caching Experiment

The benchmark runs twice against the same vLLM server, differing by one flag:

| Condition | Flag | Expected Behavior |
|-----------|------|-------------------|
| Baseline | `--no-enable-prefix-caching` | Every turn recomputes the full KV cache. TTFT scales with prompt length on every call. |
| Optimized | `--enable-prefix-caching` | Turns 2+ share a long static prefix already in the KV cache. TTFT drops significantly for reflect turns. Turn 1 is identical (cold cache). |

### Why Savings Grow With Each Turn

By the third reflection turn, the message list contains ~1100 tokens total. The static prefix (first ~750 tokens) is reused from the KV cache. vLLM only needs to compute attention over the ~350 new tokens. The savings compound with each additional turn.

### Expected Results

- Turn 1 TTFT: identical in both conditions (cold cache)
- Turn 2+ TTFT: significantly lower in optimized condition
- E2E latency: lower in optimized, more so for CVEs requiring many reflection turns
- Server logs should show 60–80%+ prefix cache hit rates on reflect calls (confirmed: 71–81% observed during setup)

---

## 10. Benchmark Dataset

30 curated Python package CVEs in `data/benchmark.json`. The original core
entries have known public PoCs; the expanded entries are candidate local
reproduction tasks and should pass `scripts/validate_benchmark.py` before they
are used for an expensive full-model run.

| CVE | Package | Type | CVSS | Status |
|-----|---------|------|------|--------|
| CVE-2023-40267 | gitpython | Command Injection / RCE | 9.8 | Verified |
| CVE-2023-32681 | requests | Credential Leak | 6.1 | Verified |
| CVE-2023-45803 | urllib3 | Information Disclosure | 4.2 | Verified |
| CVE-2024-22195 | Jinja2 | XSS (xmlattr spaces) | 5.4 | Verified |
| CVE-2024-34064 | Jinja2 | XSS (xmlattr invalid key chars) | 5.4 | Verified |
| CVE-2024-3651 | idna | Denial of Service | 6.5 | Verified |
| CVE-2024-27306 | aiohttp | Static index XSS | 6.1 | Verified ground truth; may be difficult for the 3B model |

The benchmark ground truth labels describe whether the vulnerability is known to be reproducible, not whether a given model run will reproduce it. TTFT telemetry is captured for all runs regardless of verdict. Successful generated PoCs are rerun against the patched package version and rejected when patched behavior also succeeds.

`scripts/validate_benchmark.py` performs a preflight Docker validation pass:

- vulnerable package install/import smoke check
- patched package install/import smoke check
- optional `oracle_path` differential check when an entry has a checked-in oracle script
- optional `--require-scaffolds` check that every selected entry has complete
  structured guidance

Entries may also specify `import_name` when the PyPI package name differs from
the Python import module, and `sandbox_image` when a legacy vulnerable version
requires an older Python runtime than the default `python:3.11-slim`.

---

## 11. Configuration Reference

All runtime configuration is via environment variables (read from `.env` at startup):

| Variable | Default | Description |
|----------|---------|-------------|
| `AVVA_BASE_URL` | `https://api.openai.com/v1` | LLM backend endpoint |
| `AVVA_API_KEY` | *(required)* | API key. Use `EMPTY` for vLLM. |
| `AVVA_MODEL` | `gpt-4o` | Model name passed to the API |
| `AVVA_MAX_RETRIES` | `5` | Maximum reflection turns after the initial PoC execution |
| `AVVA_DIFFERENTIAL_VALIDATION` | `true` | Rerun successful PoCs against patched versions and reject if patched also succeeds |
| `AVVA_STAGNATION_CHECK` | `true` | Skip exact duplicate PoCs and reflect instead of rerunning the sandbox |
| `AVVA_REFLECT_REGEN_ATTEMPTS` | `2` | Extra LLM calls inside reflection when the model returns an unchanged PoC |
| `AVVA_LLM_TIMEOUT` | `120` | Request timeout in seconds for each streamed LLM call |
| `AVVA_MAX_TOKENS` | `2048` | Maximum generated tokens per LLM call |
| `AVVA_REFLECT_FULL_HISTORY` | `2` | Number of recent failed attempts kept as full reflection turns |
| `AVVA_REFLECT_SCRIPT_CHARS` | `1600` | Character cap for each recent PoC script included in reflection context |
| `AVVA_REFLECT_TEXT_CHARS` | `1200` | Character cap for stdout, stderr, and introspection text in reflection context |
| `AVVA_SANDBOX_TIMEOUT` | `60` | Hard timeout (seconds) for PoC execution |
| `AVVA_SANDBOX_PROVISION_TIMEOUT` | `180` | Hard timeout (seconds) for each provisioning command |
| `AVVA_SANDBOX_IMAGE` | `python:3.11-slim` | Docker base image |
| `AVVA_RESULTS_DIR` | `results` | Directory for telemetry JSONL files |
| `AVVA_COLLECT_SERVER_METRICS` | auto | Poll vLLM `/metrics` snapshots during benchmark runs. Defaults to true for non-OpenAI backends. |
| `AVVA_SERVER_METRICS_INTERVAL` | `10` | Seconds between server metrics snapshots |
| `AVVA_SERVER_METRICS_URL` | derived | Explicit Prometheus metrics URL; otherwise derived from `AVVA_BASE_URL` |
| `HF_TOKEN` | *(required on TPU VM)* | HuggingFace token for gated models |

---

## 12. Key Files

| File | Purpose |
|------|---------|
| `avva/agent/graph.py` | Builds and compiles the LangGraph state machine |
| `avva/agent/nodes.py` | Node factory functions, `LLMClient` protocol, `route_after_execute`, `_strip_code_fences` |
| `avva/agent/state.py` | `AgentState` TypedDict, `VulnReport`, `HistoryEntry`, `Verdict`, `initial_state()` |
| `avva/agent/prompts.py` | Message list builders for each node; static prefix design for prefix caching |
| `avva/llm/client.py` | Streaming OpenAI-compatible client; returns `(text, ttft_s)` |
| `avva/sandbox/executor.py` | Full Docker container lifecycle; `SandboxResult`; `SandboxConfig` |
| `avva/telemetry.py` | Structured JSON event emitter; per-run `.jsonl` files |
| `scripts/run_avva.py` | CLI entrypoint; runs single CVE or full benchmark; prints live progress |
| `scripts/analyze_results.py` | Parses JSONL telemetry into latency tables and CSVs |
| `scripts/server_metrics.py` | Polls vLLM Prometheus metrics into per-run snapshot directories |
| `scripts/validate_benchmark.py` | Preflights benchmark package/runtime compatibility and optional oracle scripts |
| `data/benchmark.json` | 30 CVE entries with metadata, version constraints, import hints, exploit hints, and structured scaffolds |
| `data/oracles/` | Checked-in local oracle PoCs used only by benchmark preflight validation |
| `deploy/vllm_server.sh` | Launches vLLM; `baseline` (`--no-enable-prefix-caching`) or `optimized` (`--enable-prefix-caching`); supports `--model qwen-coder-7b` and `--model qwen3-30b-a3b` |
| `deploy/tpu_setup.md` | Step-by-step guide for provisioning TPU VM and harness VM on GCP |
| `notebooks/analysis.ipynb` | Merges baseline and optimized CSVs; produces TTFT comparison charts for paper |
