# AVVA — Automated Vulnerability Verification Agent

An agentic application that autonomously reproduces vulnerability reports (CVEs) to assess their validity. Built for CSE 590 A (Systems for ML, Spring 2026).

AVVA uses a **plan → generate → execute → reflect** loop powered by LangGraph, executes exploit attempts in ephemeral Docker containers, and is served by vLLM on Cloud TPUs. The primary research interest is the latency reduction that vLLM's **prefix caching** provides across reflection turns.

## Quick Start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill in AVVA_BASE_URL, AVVA_API_KEY, AVVA_MODEL
python scripts/run_avva.py --cve CVE-2023-40267
```

## Documentation

See [`AGENT.md`](AGENT.md) for full architecture, milestone status, key abstractions, and contributing guidelines.
See [`deploy/tpu_setup.md`](deploy/tpu_setup.md) for TPU deployment, including the default Llama 3B setup, the stronger `Qwen/Qwen2.5-Coder-7B-Instruct` option, and the experimental `Qwen/Qwen3-30B-A3B` MoE option for `v5litepod-4`.

## Project Structure

```
avva/          Core agent package (LangGraph graph, Docker sandbox, LLM client)
data/          Benchmark CVE dataset
scripts/       CLI tools (run agent, ingest CVEs, analyze results)
deploy/        vLLM server launch scripts and TPU setup guide
results/       Gitignored — populated during benchmark runs
notebooks/     Analysis notebooks for the paper
```
