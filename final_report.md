# AVVA: Design, Characterization, and Optimization Analysis of an Automated Vulnerability Verification Agent

Max Thompson, thompm22
Kavya Varghese, kavyav

---

## Abstract

We present AVVA (Automated Vulnerability Verification Agent), an agentic application that autonomously attempts to reproduce software CVEs by iteratively writing and executing Python proof-of-concept (PoC) exploits inside Docker sandboxes. AVVA implements a reflection/self-correction design pattern: it analyzes a vulnerability report, generates an initial exploit, executes it in isolation, and refines the code over up to five retry iterations. We deploy the agent on a benchmark of 30 CVEs drawn from the OSV database under four experimental conditions: two language models (Llama-3.2-3B-Instruct and Qwen2.5-Coder-7B-Instruct, served via vLLM on a Cloud TPU v5litepod-4), each with prefix caching enabled or disabled. Across all four conditions the agent verifies 2/30 CVEs (6.7%). End-to-end latency ranges from 67.6 s to 77.4 s per CVE on average. Prefix caching reduces mean TTFT on reflection turns by 21–24%, but this yields only a modest 9% reduction in mean per-CVE E2E latency for Qwen and a 14% *increase* for Llama. The latency bottleneck is model-dependent: sandbox overhead dominates for Llama, while LLM generation dominates for Qwen. The verification bottleneck is code-generation quality, not inference throughput. We analyze the root causes of low verification rates and identify concrete optimization opportunities.

---

## 1. Introduction

The rapid adoption of AI-powered vulnerability scanners has created a new bottleneck: open-source maintainers must now triage a large volume of AI-generated reports, most of which lack executable proof-of-concept code. AVVA addresses this by automating the reproduction step. Given a CVE identifier and a vulnerability report, AVVA produces either a *verified* verdict (the agent demonstrated exploitation on the vulnerable version and confirmed the patched version is safe) or an *unverified* verdict.

The reflection loop pattern is a natural fit for this task. Exploit code rarely succeeds on the first attempt: missing dependencies, hallucinated API calls, wrong sandbox setup, and subtle trigger conditions all require iterative refinement. A reflection agent can observe the concrete error output from each execution and produce a targeted correction.

From a systems perspective, the reflection pattern creates a distinctive workload: a growing, largely static context window that is extended by one exchange per iteration. The system prompt, the vulnerability analysis, and all prior PoC/output pairs are re-sent on every LLM call. This makes prefix caching a natural candidate optimization: the static prefix can be cached across turns, eliminating redundant prefill computation.

We evaluate two hypotheses:

1. **H1 (Caching TTFT):** Prefix caching significantly reduces TTFT on reflection turns, where the shared prefix is longest.
2. **H2 (Caching E2E):** Reduced TTFT translates to reduced end-to-end latency.

Both hypotheses rest on an underlying prediction: that the primary system bottleneck would be end-to-end latency driven by TTFT during the prefill phase of reflection turns, making prefix caching the key optimization. As Sections 4 and 5 show, measurement confirmed H1 but largely falsified the bottleneck prediction: on the models and hardware we deploy, prefill is a small fraction of per-request latency, and the dominant costs are token generation (decode) and sandbox infrastructure.

**Related work.** AVVA's agent design draws on agent-computer-interface work such as SWE-agent [6], which showed that structured execution feedback and constrained tooling materially improve an LLM agent's ability to act on software repositories; AVVA repurposes the same execute-observe-refine loop for exploit reproduction rather than issue repair, and adds differential validation against patched package versions as a task-specific oracle. On the serving side, our caching analysis builds on vLLM's PagedAttention [2] and its automatic prefix caching [7], which the multi-turn, shared-prefix structure of reflection agents is specifically positioned to exploit.

---

## 2. System Design

### 2.1 Architecture

AVVA runs across two GCP machines in the same VPC:

- **Harness VM** (n2-standard-8): Python orchestration process, Docker sandbox executor, JSONL telemetry writer.
- **TPU VM** (Cloud TPU v5litepod-4): vLLM inference server exposing an OpenAI-compatible REST API on port 8000.

The harness drives the agent loop; all LLM calls are HTTP POST requests to the TPU VM. The two models evaluated are Llama-3.2-3B-Instruct and Qwen2.5-Coder-7B-Instruct, served by vLLM with `--enable-prefix-caching` toggled as the independent variable. All final runs reported in this paper used the same Cloud TPU v5litepod-4 topology.

We initially targeted a larger Gemma-family model, but the Gemma architecture uses `head_dim=256`, which is unsupported by the Pallas attention kernels in the vllm-tpu release we deployed (0.10.1.1); larger dense models were further constrained by the 16 GB of HBM per v5litepod chip. We therefore selected two smaller open-weight models with supported architectures: a 3B general-purpose model and a 7B code-specialized model (tensor-parallel across 4 chips). As Section 5.2 discusses, this choice matters for interpreting the caching results: smaller models shift the prefill/decode balance toward decode, which bounds how much prefix caching can help.

### 2.2 Agent Loop (LangGraph State Machine)

The agent is implemented as a LangGraph cyclic graph with five nodes:

```
analyze → generate_poc → execute ──(verified | budget exhausted)──▶ finalize
                             ▲
                         reflect ◀─────────────────(otherwise)──────────┘
```

**`analyze`** (1 LLM call): Given the CVE report and an exploit scaffold (vulnerable API surface, trigger input, expected artifact), the model produces a 3–5 sentence technical analysis. This analysis is stored once and becomes part of the static prefix for all subsequent turns.

**`generate_poc`** (1 LLM call): The model writes a self-contained Python script. Success is signaled by printing `VULNERABILITY TRIGGERED: <reason>` and calling `sys.exit(0)`.

**`execute`** (0 LLM calls): Spins up a `python:3.11-slim` Docker container, pip-installs the vulnerable package version, runs the PoC script, and captures stdout/stderr/exit code/timing. If the PoC appears to succeed, a second container is provisioned to run the same script against the *patched* package; a candidate is only accepted if it succeeds on the vulnerable version and fails on the patched version (differential validation).

**`reflect`** (1 LLM call per iteration): Given the bounded execution history, the model produces a revised PoC. A stagnation check prevents re-executing text-identical scripts.

**`finalize`** (0 LLM calls): Assigns the final verdict and writes the JSONL trace.

The retry budget is fixed at 5 iterations (`AVVA_MAX_RETRIES=5`), giving a theoretical maximum of 7 LLM calls per CVE (analyze + generate_poc + 5 × reflect).

### 2.3 Prompt Design and Prefix Caching Strategy

Every LLM call sends the full conversation history as a message list. This is necessary because vLLM's prefix caching operates by hashing message prefixes:

| Turn | Messages sent |
|------|--------------|
| analyze | \[system\], \[user: analyze + CVE report\] |
| generate_poc | \[system\], \[user: analyze + CVE\], \[asst: analysis\], \[user: generate_poc\] |
| reflect-1 | … same prefix …, \[asst: poc₁\], \[user: feedback₁\] |
| reflect-2 | … same prefix …, \[asst: poc₁\], \[user: feedback₁\], \[asst: poc₂\], \[user: feedback₂\] |

The static prefix (system prompt + analyze prompt + CVE report + analysis + generate_poc prompt) is byte-for-byte identical from `generate_poc` onward for a given CVE. With prefix caching enabled, vLLM hashes this prefix, finds a cache hit on subsequent turns, and skips the prefill computation for those tokens. The reflection history is bounded (older iterations are summarized) to keep prompts within the model's context window while preserving cache locality on the static prefix.

---

## 3. Implementation

### 3.1 Sandbox Executor

Each execution invokes the Docker SDK (`container.exec_run`) to:
1. Syntax-check the PoC (`python -m py_compile`)
2. `pip install <package><version_spec>`
3. Capture `pip show` and `dir()` introspection for the model's feedback
4. Optionally `apt-get install git` and `git clone` the target repository
5. Execute `python /poc.py` under a 60 s timeout
6. For success candidates, repeat steps 1–5 with the patched version

Containers are destroyed unconditionally after each attempt.

### 3.2 Telemetry

Every agent run emits a JSONL file. Each line is a typed event:
- `llm_call_complete`: records `node`, `iteration`, `ttft_s`, `generation_time_s`
- `sandbox_provision_complete`: records `provisioning_ms`
- `sandbox_exec_complete`: records `execution_ms`, `poc_succeeded`, `exit_code`, `progress_score`
- `run_complete`: records `e2e_latency_s`, `verdict`

The harness also samples vLLM's Prometheus `/metrics` endpoint every 10 seconds while each benchmark is running. These server-side snapshots record prefix-cache hit counters, prompt and generation token counters, request queue time, prefill time, decode time, KV-cache utilization, and preemption counters. All metrics reported in this paper are computed directly from these JSONL files, per-experiment CSV summaries, and vLLM metrics snapshots.

### 3.3 Benchmark

The benchmark comprises 30 CVEs spanning Python packages including `requests`, `gitpython`, `bleach`, `oauthlib`, `waitress`, `Django`, `Tornado`, `Starlette`, `pygments`, `autobahn`, and others. Each CVE entry specifies the vulnerable and patched package versions, sandbox image, and an exploit scaffold. Ground-truth oracle scripts confirm each CVE is reproducible.

The benchmark was selected to exercise both pure library vulnerabilities and vulnerabilities that require realistic framework setup. It includes 25 distinct Python packages; `Django` appears four times, `Jinja2` and `Pygments` appear twice, and all other packages appear once. The following table groups the CVEs by exploit class.

| Vulnerability Class | Count | Examples |
|---------------------|------:|----------|
| Availability / parser robustness | 12 | `idna`, `sqlparse`, `markdown2`, `Django` |
| Input sanitization / web output | 7 | `Jinja2`, `aiohttp`, `twisted`, `bleach` |
| HTTP protocol/header handling | 5 | `requests`, `urllib3`, `waitress`, `autobahn` |
| Serialization / cryptographic misuse | 3 | `PyJWT`, `python-jose`, `PyDrive2` |
| Filesystem / path handling | 2 | `starlette`, `setuptools` |
| Command execution / unsafe options | 1 | `gitpython` |

This mix is intentionally challenging for a reflection agent. Some CVEs can be triggered with a short pure-Python script, while others require constructing a minimal HTTP server, WSGI/ASGI application, parser workload, or cryptographic verification path before the vulnerable behavior is observable.

---

## 4. Evaluation

### 4.1 Experimental Matrix

Four conditions were evaluated, each running the full 30-CVE benchmark:

| Condition | Model | Prefix Caching | Dir |
|-----------|-------|---------------|-----|
| A | Llama-3.2-3B | Disabled | `no_prefix_cache_llama_final` |
| B | Llama-3.2-3B | Enabled | `with_prefix_cache_llama_final` |
| C | Qwen2.5-Coder-7B | Disabled | `no_prefix_cache_qwen_final2` |
| D | Qwen2.5-Coder-7B | Enabled | `with_prefix_cache_qwen_final` |

Each condition produced one JSONL file per CVE and one rolled-up CSV.

### 4.2 Verification Rate

All four conditions achieve the same verification rate: 2/30 CVEs (6.7%). The two verified CVEs are `CVE-2024-22195` and `CVE-2024-34064`, verified in all four conditions. Both are attribute-injection/XSS flaws in Jinja2's `xmlattr` filter (the latter is the incomplete-fix follow-up to the former), so the agent effectively verified one vulnerability pattern rather than two independent CVEs. E2E latency for these two CVEs ranges from 10.5 s to 11.1 s; all were verified on the first PoC attempt, before any reflection turns were needed.

The identical success rate across models and caching conditions indicates that the primary failure driver is not inference throughput but code generation quality: the models produce syntactically valid code that tests the wrong API surface, and the reflection loop cannot recover within the five-iteration budget.

### 4.3 Progress Scores

Success rate alone hides an important difference between models. AVVA assigns each attempt a progress score from 0 to 5, and we compute the best score reached for each CVE:

| Score | Meaning |
|-------|---------|
| 0 | Generated script failed Python syntax checking |
| 1 | Package installation, provisioning, or import failed |
| 2 | Exploit script ran but failed or crashed before triggering the vulnerability |
| 3 | Script exited cleanly but did not print the required success marker |
| 4 | Vulnerable-version success candidate, but differential validation did not pass |
| 5 | Verified differential success: vulnerable version succeeds and patched version fails |

| Condition | Mean Best Score | Score 4 Near Misses | Score 5 Verified |
|-----------|-----------------|---------------------|------------------|
| A: Llama No Cache | 2.63 | 3 | 2 |
| B: Llama Cache | 2.60 | 5 | 2 |
| C: Qwen No Cache | 2.90 | 11 | 2 |
| D: Qwen Cache | 2.83 | 10 | 2 |

Qwen does not increase the number of final verified CVEs, but it reaches score 4 on 10–11 CVEs, compared with 3–5 CVEs for Llama. This suggests Qwen is better at generating plausible trigger scripts, but many candidates are rejected by differential validation because they also succeed on the patched package or do not demonstrate a version-specific vulnerability. In other words, Qwen improves proximity to success but not final exploit specificity.

### 4.4 Time to First Token

H1 is confirmed: prefix caching reduces TTFT on reflection turns.

| Condition | Node | No Cache TTFT | Cache TTFT | Reduction |
|-----------|------|--------------|------------|-----------|
| Llama | generate_poc | 106 ms | 75 ms | 29% |
| Llama | reflect | 149 ms | 117 ms | 21% |
| Qwen | generate_poc | 120 ms | 80 ms | 33% |
| Qwen | reflect | 166 ms | 126 ms | 24% |

The `analyze` node shows negligible change (it has no cacheable prefix yet). The `generate_poc` reduction is large despite being the first cache hit; the `reflect` reduction is consistent across all iterations.

![Figure 1: Mean TTFT by node and caching condition](figures/ttft_by_node.png)
*Figure 1: Mean TTFT (ms) per agent node for Llama-3.2-3B (left) and Qwen2.5-Coder-7B (right), with and without prefix caching.*

### 4.5 End-to-End Latency

| Condition | Mean E2E (s) | Median E2E (s) | Std Dev (s) |
|-----------|-------------|----------------|-------------|
| A: Llama No Cache | 67.6 | 48.2 | 63.3 |
| B: Llama Cache | 77.4 | 48.9 | 90.3 |
| C: Qwen No Cache | 74.8 | 60.6 | 52.8 |
| D: Qwen Cache | 68.1 | 55.4 | 48.4 |

![Figure 2: CDF of per-CVE E2E latency](figures/e2e_latency_cdf.png)
*Figure 2: CDF of per-CVE E2E latency across all four conditions. Vertical dotted lines mark the condition means.*

H2 is only partially confirmed. For Qwen, prefix caching yields a 9% reduction in mean E2E latency (74.8 s → 68.1 s). For Llama, the cached condition is 14% slower on average (67.6 s → 77.4 s), but this difference is not visible at the median: the two Llama conditions are nearly identical (48.2 s vs. 48.9 s). The mean slowdown is driven by high variance (σ = 90.3 s vs. 63.3 s) and a small number of long-tail CVE runs, with maximum E2E latency increasing from 337 s to 408 s. The server-side metrics in Section 4.8 show no queueing, no preemptions, and very low KV-cache usage, so we interpret this as workload and cloud-runtime variance rather than evidence of a systematic prefix-cache regression. The per-node generation times in Section 4.7 make the proximate cause concrete: per-call generation time rose in the cached Llama run (generate_poc 2.29 s → 3.21 s; reflect 3.28 s → 3.48 s) while server-side generation throughput was unchanged at ~124 tokens/s (Section 4.8): the model emitted more tokens per turn in that run, which is sampling variance in output length, not slower serving.

### 4.6 Time Budget Breakdown

The reason E2E benefits are modest despite meaningful TTFT reduction becomes clear when we examine how total time is allocated:

| Condition | LLM Generation | Sandbox Provision | Sandbox Execution |
|-----------|---------------|------------------|-------------------|
| A: Llama No Cache | 31% | 39% | 29% |
| B: Llama Cache | 28% | 31% | 40% |
| C: Qwen No Cache | 63% | 22% | 11% |
| D: Qwen Cache | 61% | 25% | 11% |

Percentages are computed against total per-CVE E2E wall-clock time; the sandbox columns count only the vulnerable-version runs. The remainder (rows sum to 96–99%) is harness overhead and the differential-validation runs against patched packages, whose sandbox time is not attributed to the provision/execution columns.

![Figure 3: E2E time budget breakdown](figures/time_budget.png)
*Figure 3: E2E time budget breakdown by component across all four conditions.*

For Llama, LLM generation is only 28–31% of E2E time; sandbox overhead (provision + execution) accounts for 55–69%. Reducing TTFT by 21–29% therefore has a limited impact on the overall wall-clock time. Sandbox provisioning alone averages 3,983–4,143 ms per attempt; with five reflection iterations per CVE, this adds up to approximately 20 s of provisioning overhead per CVE.

For Qwen, the model's larger size (7B vs. 3B parameters) means LLM generation dominates at 61–63%. Here, prefix caching saves 1,249 s vs. 1,418 s of generation time across 30 CVEs, a 12% raw reduction. Sandbox overhead is proportionally smaller (33%), consistent with the Qwen TPU deployment having lower sandbox provision times (mean 1,526–1,663 ms, vs. 3,983–4,143 ms for Llama).

### 4.7 Generation Time by Node

| Condition | analyze | generate_poc | reflect |
|-----------|---------|-------------|---------|
| A: Llama No Cache | 1.30 s | 2.29 s | 3.28 s |
| B: Llama Cache | 1.75 s | 3.21 s | 3.48 s |
| C: Qwen No Cache | 1.58 s | 4.54 s | 4.59 s |
| D: Qwen Cache | 2.14 s | 3.90 s | 4.06 s |

Qwen spends roughly 2× longer generating text per turn compared to Llama, consistent with its larger parameter count. The Qwen cache condition shows a modest improvement in `generate_poc` (4.54 s → 3.90 s, 14%) and `reflect` (4.59 s → 4.06 s, 12%), consistent with the TTFT reduction translating into reduced time-to-generate-first-tokens.

### 4.8 Server-Side vLLM Metrics

The vLLM Prometheus snapshots confirm that prefix caching affected the expected part of inference: prefill. We compute these values from deltas between the first and final metrics snapshots in each run, excluding any server activity before benchmark collection started.

| Condition | Requests | Prefix Hit Rate | Avg Prefill | Avg Decode | Server E2E | Queue Time | Prompt Tok/s | Gen Tok/s | Max KV Usage | Preemptions |
|-----------|---------:|----------------:|------------:|-----------:|-----------:|-----------:|-------------:|----------:|-------------:|------------:|
| A: Llama No Cache | 219 | 0% | 68.5 ms | 2.70 s | 2.76 s | 0.055 ms | 29,901 | 124.2 | 1.25% | 0 |
| B: Llama Cache | 209 | 55.4% | 37.4 ms | 3.01 s | 3.05 s | 0.060 ms | 56,850 | 123.8 | 1.58% | 0 |
| C: Qwen No Cache | 353 | 0% | 101.9 ms | 3.84 s | 3.95 s | 0.044 ms | 23,507 | 99.2 | 1.07% | 0 |
| D: Qwen Cache | 338 | 74.2% | 34.5 ms | 3.59 s | 3.62 s | 0.044 ms | 68,840 | 101.3 | 1.07% | 0 |

These metrics show that prefix caching was active and effective: cached runs achieved 55.4% and 74.2% prefix-cache hit rates, and average prefill time fell by 45% for Llama (68.5 ms → 37.4 ms) and 66% for Qwen (101.9 ms → 34.5 ms). However, decode time dominates server-side request latency: in the Qwen cache run, average decode time is 3.59 s out of 3.62 s average server E2E latency. Queueing is effectively absent (0.04–0.06 ms), KV-cache utilization is low (maximum 1.1–1.6%), and no preemptions occur. This means the observed workload is not queue-bound or KV-cache-capacity-bound; under the sequential harness, most server-side latency comes from token generation.

---

## 5. Discussion

### 5.1 Why Verification Rate Is Low

Post-hoc analysis of the JSONL telemetry identifies three dominant failure modes:

**Hallucinated API surface (dominant):** Out of 189 executed (non-duplicate) sandbox attempts in the Llama baseline, 105 produce `NOT TRIGGERED`: code that runs without error but exercises the wrong code path. The model invokes non-existent attributes (`autobahn.twisted`, `waitress.Server`, `oauthlib.oauth2.util`) or misspells method names based on training-data knowledge of a different package version. The reflection loop cannot recover because the error is silent (correct exit code, wrong behavior).

**Python version incompatibility:** Several packages, including `bleach` (CVE-2020-6802) and `pygments` (CVE-2021-27291), fail every iteration with `ImportError: cannot import name 'Mapping' from 'collections'`. This is a Python 3.10 breaking change; the sandbox always runs Python 3.11. The model cannot fix this; it requires a per-CVE sandbox image override.

**Framework setup complexity:** CVEs in `Django`, `Tornado`, `waitress`, and `Starlette` require a running WSGI/ASGI application before the vulnerability can be triggered. The reflection loop must iteratively discover and fix missing `django.setup()` calls, `IOLoop` initialization, and ASGI object hierarchies, a multi-step boilerplate problem that exhausts the five-iteration budget before the actual exploit attempt.

The final telemetry supports this diagnosis. The following table groups attempt-level outcomes across all four final runs. Counts are not unique CVEs; they count scored execution or validation events emitted by the harness. The five scored rows exclude attempts skipped by the duplicate check, so the rows are mutually exclusive. The last column reports how many distinct CVEs saw at least one such event.

| Failure / Outcome Class | Attempt-Level Events | CVEs Affected |
|-------------------------|---------------------:|--------------:|
| Exploit ran but failed or crashed before trigger | 421 | 28 |
| Duplicate/stagnated PoC skipped before sandbox execution | 363 | 25 |
| Syntax failure | 92 | 15 |
| Vulnerable-version candidate rejected by differential validation | 77 | 13 |
| Clean exit without required success marker | 38 | 10 |
| Verified differential success | 8 | 2 |

Two patterns stand out. First, most failures occur after the script is syntactically valid and the package is installed: the agent usually reaches the vulnerable package but does not exercise the correct trigger. Second, Qwen produces many more near misses than Llama. Differential validation rejects candidates for 10–11 distinct CVEs per Qwen run, whereas the Llama runs reach differential rejection on only 3–5 CVEs per run. This is consistent with the progress-score analysis: Qwen often generates plausible but insufficiently specific PoCs.

### 5.2 Why Prefix Caching Does Not Dominate E2E

This result directly revises our initial hypothesis. We predicted that TTFT during reflection-turn prefill would be the primary system bottleneck and prefix caching the key optimization. Prefix caching works exactly as advertised, but the bottleneck it targets turned out to be a small share of end-to-end time.

The TTFT improvements from prefix caching are real and consistent (21–33%). But TTFT is a small fraction of total LLM generation time (mean TTFT across all conditions is 80–183 ms; mean generation time is 1.3–4.6 s), so caching reduces per-turn LLM latency by a few hundred milliseconds at most. For Llama, where sandbox overhead consumes 55–69% of E2E time, this is a second-order effect. The insight is that prefix caching is most impactful when (a) the model generates long outputs (high decode time relative to prefill), (b) the context grows large enough that prefill dominates, and (c) non-LLM overhead is small. With 3B and 7B models on TPU hardware, prefill is fast; most of the latency is in token generation, which caching cannot reduce.

### 5.3 Optimization Opportunities

**Sandbox provisioning (highest impact for Llama):** At 3,983–4,143 ms average provisioning time per attempt, and with five iterations per CVE, provisioning adds ~20 s to each Llama CVE run, nearly 30% of total E2E time. Three approaches could reduce this:

1. *Container reuse:* Keep a warm pool of pre-provisioned containers with the target package already installed. Re-run attempts would only incur the `pip install` step, not container startup.
2. *Parallel execution:* Because CVEs are independent, multiple CVEs can run concurrently on the harness VM. The current sequential execution leaves significant CPU and memory idle.
3. *Lazy provisioning:* Spin up the container in parallel with the LLM's `generate_poc` call; the container will be ready by the time the PoC script is produced.

**Code generation quality (highest impact for verification rate):** The agent's primary failure is not latency but incorrect code. Concrete improvements include:
- A pre-generation introspection step that enumerates the actual installed package's public API (`pip show --files`, `dir()` walk) and injects it into the prompt before the first PoC attempt.
- Per-CVE Python version overrides in `benchmark.json` to route legacy packages to `python:3.9-slim` sandboxes.
- Structured boilerplate fields in the benchmark for framework CVEs (minimal working Django/Tornado setup) that the model must preserve.

**Larger models:** The gap between Llama-3.2-3B and Qwen2.5-Coder-7B in generation time (3.28 s vs. 4.59 s per reflect turn) suggests Qwen is generating more tokens, likely more verbose PoC scripts. Neither model achieves meaningfully better verification rate; a stronger model (13B+ parameters) would likely improve code generation quality more than any systems optimization.

**Prefix caching at larger scale:** The TTFT benefits we observe (21–33%) would compound on longer contexts. In a production deployment where the system prompt and CVE report together exceed 2,000 tokens, the prefill cost would be proportionally larger and caching would save more absolute time. At our scale the static prefix is relatively short, limiting the benefit.

### 5.4 Design Lessons

Several architecture changes were necessary for the benchmark results to be meaningful. The most important was differential validation. Early versions of the harness accepted scripts that merely printed the success marker; this produced false positives when a script succeeded on both vulnerable and patched versions. Requiring the same PoC to fail against the patched package converted these cases into score-4 near misses and prevented them from inflating the final verification rate.

The second lesson is that execution feedback needs structure. Raw stdout/stderr is useful for debugging, but the progress score, failure stage, package evidence, import evidence, and patched-run evidence make failures comparable across runs. These fields enabled the score analysis in Section 4.3 and made it possible to distinguish syntax failures, setup failures, failed triggers, false positives, and verified successes.

The third lesson is that reflection can stagnate without explicit controls. Anti-stagnation checks skipped 363 duplicate PoCs across the final runs, affecting 25 CVEs. This avoided wasting sandbox time on exact repeats, but it also exposed a deeper limitation: once the model locks onto an incorrect API path, additional reflection turns often produce minor edits rather than a new exploit strategy. More retries alone are unlikely to solve this without stronger scaffolds, richer package introspection, or external retrieval.

Finally, server metrics are necessary to interpret agent-level latency. The client-side TTFT and E2E logs show that prefix caching changes response latency, but the vLLM metrics explain why the effect is bounded: prefill time improves, queueing and KV pressure are negligible, and decode dominates server-side latency. Without those server-side counters, it would be easy to over-attribute E2E variance to prefix caching itself.

### 5.5 Limitations

This evaluation is a workload characterization rather than a statistically powered benchmark. We run one full benchmark per condition, so cloud noise, package-install variability, and model-serving variance can affect individual latency outliers. The benchmark contains 30 Python-package CVEs and does not cover binary exploitation, kernel bugs, browser vulnerabilities, multi-service deployments, or vulnerabilities that require privileged host interaction. The final runs use sequential single-client harness execution, so the results do not measure vLLM throughput under production concurrency. Finally, vLLM's Prometheus metrics characterize request-level serving behavior, but they do not expose TPU hardware counters such as HBM bandwidth, MXU utilization, or XLA compilation/cache behavior; therefore, we cannot directly classify individual requests as memory-bound or compute-bound.

---

## 6. Conclusion

AVVA demonstrates a functional reflection-loop agent for automated vulnerability verification, deployed end-to-end on Cloud TPU v5litepod-4 hardware with vLLM serving two open-weight models. Across 30 CVEs and four experimental conditions, the system achieves a 6.7% verification rate (2/30) and mean E2E latency of 67.6–77.4 s per CVE.

Prefix caching delivers its promised TTFT reduction (21–33% across nodes), but its E2E impact depends on which component dominates the run. For the smaller Llama-3.2-3B model, sandbox provisioning and execution dominate wall-clock latency, so reducing TTFT has little effect on total runtime. For Qwen2.5-Coder-7B, LLM generation is the larger share of E2E time, and caching yields a modest 9% E2E improvement. Across both models, the primary obstacle to higher verification rates is code generation quality (specifically, hallucinated API surfaces and Python version mismatches) rather than any systems-level latency constraint.

The most impactful optimization is container reuse or a warm-pool architecture, which would eliminate 20+ seconds of provisioning overhead per CVE for the current Llama workload. Prefix caching remains valuable and should be kept enabled; its benefits will grow with larger models and longer context windows.

---

## References

1. LangChain, Inc. "LangGraph: Agent Orchestration Framework for Reliable AI Agents." https://www.langchain.com/langgraph
2. Woosuk Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." arXiv:2309.06180, 2023. https://arxiv.org/abs/2309.06180
3. Google. "OSV: Open Source Vulnerabilities." https://osv.dev/
4. Meta AI. "Llama-3.2-3B-Instruct Model Card." https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
5. Binyuan Hui et al. "Qwen2.5-Coder Technical Report." arXiv:2409.12186, 2024. https://arxiv.org/abs/2409.12186
6. John Yang et al. "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering." NeurIPS 2024. https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html
7. vLLM Project. "Automatic Prefix Caching." vLLM Documentation. https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html
