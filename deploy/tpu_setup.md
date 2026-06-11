# TPU + vLLM Setup Guide
 
This guide walks through provisioning the two GCP resources needed for the AVVA benchmark:
 
1. **TPU VM** — runs the vLLM inference server (Llama 3.2 3B Instruct by default, Qwen2.5-Coder 7B for stronger code generation, or Qwen3-30B-A3B as an experimental larger MoE option)
2. **Harness VM** — runs the AVVA agent and Docker sandboxes
 
Both VMs should be in the same GCP project and VPC so the harness can reach the TPU VM over an internal IP without a firewall rule.
 
> **Reference**: The UW GitLab starter guide at https://gitlab.cs.washington.edu/zezhou/vllm-tpu-starter covers vLLM-on-TPU basics and should be consulted alongside this document, as TPU runtime versions change frequently.
 
---
 
## Prerequisites
 
- GCP project with TPU quota (request `v5e` quota in `us-central2` or `europe-west4`)
- `gcloud` CLI installed, authenticated, and configured with the target project:
  `gcloud auth login && gcloud config set project <your-gcp-project-id>`
 
Set these shell variables for the commands below:
 
```bash
export ZONE=us-west1-c
export TPU_NAME=avva-tpu
export TPU_NAME4=avva-tpu4
export TPU_RUNTIME=tpu-ubuntu2204-base
export HARNESS_VM_NAME=avva-harness
export REGION=us-west1
```
 
---
 
## 1. Create the TPU VM
 
Llama 3.2 3B Instruct is the default benchmark model because it fits on a
single TPU chip (`v5litepod-1`). For stronger models, use a 4-chip slice
(`v5litepod-4`) for either Qwen2.5-Coder 7B or the experimental Qwen3-30B-A3B
MoE model.
 
```bash
# Default / cheapest Llama setup:
export ACCELERATOR_TYPE=v5litepod-1

gcloud compute tpus tpu-vm create "$TPU_NAME" \
    --zone="$ZONE" \
    --accelerator-type="$ACCELERATOR_TYPE" \
    --version="$TPU_RUNTIME"

# Stronger model setup:
# export ACCELERATOR_TYPE=v5litepod-4
gcloud compute tpus tpu-vm create "$TPU_NAME4" \
    --zone="$ZONE" \
    --accelerator-type=v5litepod-4 \
    --version="$TPU_RUNTIME" \
    --boot-disk-size=300GB
```

SSH into the TPU VM:

```bash
gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
    --zone="$ZONE"
```

For a `v5litepod-4` model run, use `"$TPU_NAME4"` in the SSH and describe
commands instead.

---

## 2. Clone AVVA and install dependencies on the TPU VM
 
First, generate an SSH key on the TPU VM and add it to your GitHub account (required to clone the private repository):
 
```bash
# Inside the TPU VM shell
 
# Generate an SSH key
ssh-keygen -t ed25519 -C "tpu-vm" -f ~/.ssh/id_ed25519 -N ""
 
# Start the ssh-agent in the background and add the key
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
 
# Print the public key to copy it
cat ~/.ssh/id_ed25519.pub
# Copy the printed output and add it to GitHub (Settings -> SSH and GPG keys)
```
 
Now clone the repository and install the dependencies:

```bash
# Inside the TPU VM shell
git clone git@github.com:kavyamaria/cs590-systems-for-ml-mini-project.git avva
cd avva

# Install JAX and vLLM dependencies using the TPU requirements file
pip install -r deploy/tpu_requirements.txt
```

> **Post-install fixes required** — vllm-tpu 0.10.1.1 has two packaging bugs that must be
> corrected manually after the requirements file install:
>
> **1. torch / torch_xla version mismatch**
> vllm-tpu pins `torch_xla==2.8.0` but its `torch` dependency is unpinned, so pip resolves
> the latest torch (2.12+), which is binary-incompatible with torch_xla 2.8.0 (`_XLAC.so`
> references symbols removed in newer PyTorch). Force-downgrade torch to match:
>
> ```bash
> pip install "torch==2.8.0" "torch_xla[pallas,tpu]==2.8.0"
> ```
>
> **2. transformers 5.x API incompatibility**
> vllm 0.10.1.1 calls `tokenizer.all_special_tokens_extended`, an attribute removed in
> transformers 5.0. Downgrade to the 4.x series:
>
> ```bash
> pip install "transformers>=4.40,<5.0"
> ```

Verify the TPU is visible to JAX:
 
```bash
python -c "import jax; print(jax.devices())"
# Expected: [TpuDevice(id=0, ...), TpuDevice(id=1, ...), ...]
```
 
---
 
## 3. Configure and start the vLLM server

> **Model note**: Gemma 4 E4B was the intended model, but Gemma models use
> `head_dim=256`, which is blocked by the vllm-tpu 0.10.1.1 Pallas kernels used
> here. The current experiment uses `meta-llama/Llama-3.2-3B-Instruct`
> (`head_dim=128`). Accept the model license on Hugging Face and set `HF_TOKEN`
> in your environment if required by your account/model access.

> **Qwen option**: `Qwen/Qwen2.5-Coder-7B-Instruct` is a stronger
> code-specialized candidate for vulnerability reproduction. Use
> `v5litepod-4` and `TP_SIZE=4` for this model. A 1-chip `v5litepod-1`
> has only 16 GB HBM, which is too tight for 7.6B BF16 weights plus KV cache
> and runtime overhead at the benchmark context length.

> **Qwen3 MoE option**: `Qwen/Qwen3-30B-A3B` is an experimental larger
> mixture-of-experts candidate. Use `v5litepod-4` and `TP_SIZE=4`. It is much
> tighter on memory than Qwen2.5-Coder 7B, so start with `MAX_MODEL_LEN=4096`.
> Only try `MAX_MODEL_LEN=8192` after a successful server startup and smoke
> request.

> **Disk note for Qwen3**: Qwen3-30B-A3B downloads tens of GB of Hugging Face
> weight shards. If startup fails with `No space left on device` while
> downloading `*.safetensors`, the TPU VM's boot disk or default
> `~/.cache/huggingface` cache is full. Use a larger mounted disk for
> `HF_HOME`/`AVVA_HF_HOME`, or delete incomplete model-cache downloads before
> retrying.

> **Memory note**: `MAX_MODEL_LEN=8192` is the target context length for the
> benchmark. If vLLM reports TPU memory pressure during startup, reduce this
> only as a last resort and record the change in the paper/results.

```bash
# --- MODEL CONFIGURATION: default Llama 3B on v5litepod-1 ---
export AVVA_MODEL=meta-llama/Llama-3.2-3B-Instruct
export TP_SIZE=1          # match the number of TPU chips (1 for v5e-1)
export HF_TOKEN=<your-huggingface-token>

export MAX_MODEL_LEN=8192
 
# Baseline run (no prefix caching)
HF_TOKEN=$HF_TOKEN bash deploy/vllm_server.sh baseline

# OR optimized run (with prefix caching)
HF_TOKEN=$HF_TOKEN bash deploy/vllm_server.sh optimized
```

For Qwen2.5-Coder 7B on `v5litepod-4`:

```bash
export AVVA_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
export TP_SIZE=4
export HF_TOKEN=<your-huggingface-token>
export MAX_MODEL_LEN=8192

# Baseline run
HF_TOKEN=$HF_TOKEN bash deploy/vllm_server.sh baseline --model qwen-coder-7b

# OR optimized run
HF_TOKEN=$HF_TOKEN bash deploy/vllm_server.sh optimized --model qwen-coder-7b
```

For Qwen3-30B-A3B on `v5litepod-4`:

```bash
export AVVA_MODEL=Qwen/Qwen3-30B-A3B
export TP_SIZE=4
export HF_TOKEN=<your-huggingface-token>
export MAX_MODEL_LEN=4096

# Recommended for Qwen3: put the Hugging Face cache on a disk with at least
# 100 GB free before first startup.
mkdir -p /mnt/disks/avva-model-cache/huggingface
export AVVA_HF_HOME=/mnt/disks/avva-model-cache/huggingface

# Baseline run
HF_TOKEN=$HF_TOKEN bash deploy/vllm_server.sh baseline --model qwen3-30b-a3b

# OR optimized run
HF_TOKEN=$HF_TOKEN bash deploy/vllm_server.sh optimized --model qwen3-30b-a3b
```

If Qwen3-30B-A3B starts successfully and the harness needs more context for
long reflection traces, retry with `export MAX_MODEL_LEN=8192`. Record the
context length in the run notes because it affects both memory use and TTFT.

If `/mnt/disks/avva-model-cache` does not exist, either mount a larger data
disk there or choose another path with sufficient free space. Check space with:

```bash
df -h
du -sh ~/.cache/huggingface 2>/dev/null || true
du -sh "$AVVA_HF_HOME" 2>/dev/null || true
```

To clear an incomplete failed Qwen3 download from the default cache before
retrying on the larger cache:

```bash
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B
rm -rf ~/.cache/huggingface/xet
```

The server listens on port 8000. Note the internal IP of this VM for the harness configuration:

```bash
gcloud compute tpus tpu-vm describe "$TPU_NAME" \
    --zone="$ZONE" \
    --format="value(networkEndpoints[0].ipAddress)"
```

For Qwen2.5-Coder 7B or Qwen3-30B-A3B on the 4-chip TPU, describe
`"$TPU_NAME4"` instead.

---

## 4. Create the Harness VM

This is a regular CPU VM that runs the AVVA agent and Docker containers. It does not need a GPU or TPU.

```bash
gcloud compute instances create "$HARNESS_VM_NAME" \
    --zone="$ZONE" \
    --machine-type=n2-standard-8 \
    --image-family=debian-12 \
    --image-project=debian-cloud \
    --boot-disk-size=200GB
```

SSH in and install dependencies:

```bash
gcloud compute ssh "$HARNESS_VM_NAME" \
    --zone="$ZONE"
```

```bash
# Inside the harness VM shell

# Install Docker
curl -fsSL https://get.docker.com | bash
sudo usermod -aG docker "$USER"
newgrp docker   # apply group membership without logging out

# Install Python 3.11
sudo apt-get install -y python3.11 python3.11-venv
```

Generate an SSH key on the harness VM and add it to GitHub:

```bash
# Inside the harness VM shell
ssh-keygen -t ed25519 -C "harness-vm" -f ~/.ssh/id_ed25519 -N ""
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
```

Copy the printed public key into GitHub:

1. Go to GitHub → Settings → SSH and GPG keys.
2. Click "New SSH key".
3. Paste the full `ssh-ed25519 ... harness-vm` line.

Verify GitHub SSH access, then clone AVVA:

```bash
ssh -T git@github.com
git clone git@github.com:kavyamaria/cs590-systems-for-ml-mini-project.git avva
cd avva

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Verify the local package is importable. This prevents "No module named 'avva'".
python -c "import avva; print(avva.__file__)"
```

---

## 5. Configure the Harness

```bash
# Inside avva/ on the harness VM
cp .env.example .env
```

Edit `.env`:

```bash
# Point at the TPU VM's internal IP
TPU_VM_IP=<TPU_VM_INTERNAL_IP>
AVVA_BASE_URL=http://$TPU_VM_IP:8000/v1
AVVA_API_KEY=EMPTY          # vLLM doesn't validate the key
AVVA_MODEL=meta-llama/Llama-3.2-3B-Instruct
# For the Qwen2.5-Coder 7B run, use:
# AVVA_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
# For the Qwen3 MoE run, use:
# AVVA_MODEL=Qwen/Qwen3-30B-A3B
 
AVVA_MAX_RETRIES=5
AVVA_DIFFERENTIAL_VALIDATION=true
AVVA_STAGNATION_CHECK=true
AVVA_REFLECT_REGEN_ATTEMPTS=2
AVVA_LLM_TIMEOUT=120
AVVA_MAX_TOKENS=2048
# Bound reflection prompt growth so later retry turns fit the vLLM context.
# If you still hit context-length errors, lower these to 1 / 1000 / 800.
AVVA_REFLECT_FULL_HISTORY=2
AVVA_REFLECT_SCRIPT_CHARS=1600
AVVA_REFLECT_TEXT_CHARS=1200
AVVA_TEMPERATURE=0
AVVA_COLLECT_SERVER_METRICS=true
AVVA_SERVER_METRICS_INTERVAL=10
# Optional; defaults to AVVA_BASE_URL with path /metrics.
# AVVA_SERVER_METRICS_URL=http://$TPU_VM_IP:8000/metrics
AVVA_SANDBOX_TIMEOUT=60
AVVA_SANDBOX_PROVISION_TIMEOUT=180
AVVA_RESULTS_DIR=results
```
 
Verify the connection:
 
```bash
curl http://$TPU_VM_IP:8000/v1/models
# Should return a JSON list containing the model you launched.

curl http://$TPU_VM_IP:8000/metrics | head
# Should return Prometheus metrics from vLLM. The benchmark harness snapshots
# this endpoint into each run output directory.
```

Validate the benchmark package/runtime compatibility before spending TPU time
on a full run:

```bash
python scripts/validate_benchmark.py \
    --benchmark data/benchmark.json \
    --require-scaffolds \
    --json-out results/benchmark_validation.json
```

Entries with `oracle_path` also run their checked-in local oracle against both
the vulnerable and patched package versions. These oracle scripts are validation
assets only; the agent prompt receives the structured scaffold fields, not the
oracle source code.

Verify the harness is not accidentally pointing at OpenAI:

```bash
grep '^AVVA_' .env
env | grep '^AVVA_' || true
```

For a vLLM run, `AVVA_BASE_URL` must be the TPU internal IP URL and
`AVVA_API_KEY` must be `EMPTY`. If `env | grep '^AVVA_'` shows stale shell
variables, either unset them or override them on the run command:

```bash
unset AVVA_BASE_URL AVVA_API_KEY AVVA_MODEL
```

---

## 6. Run the Benchmark

```bash
# On the harness VM, with .venv activated
cd ~/avva
source .venv/bin/activate
python -c "import avva; print(avva.__file__)"
set -a
source .env
set +a
curl "$AVVA_BASE_URL/models"

# Full benchmark run (all 30 CVEs)
python scripts/run_avva.py \
    --benchmark data/benchmark.json \
    --output results/baseline     # or results/optimized

# Add --verbose to print model-visible analysis, generated PoCs, TTFT, and sandbox output live.
# run_avva.py also writes a CSV summary beside the JSONL logs, e.g. results/baseline/baseline.csv.
# For vLLM backends, run_avva.py also writes Prometheus server snapshots to
# results/baseline/server_metrics/. Use --no-collect-server-metrics to disable this.

# Analyze results
python scripts/analyze_results.py \
    --results results/baseline \
    --label baseline \
    --csv results/baseline.csv
```

Run once with `vllm_server.sh baseline` and once with `vllm_server.sh optimized`, saving results to separate directories. The `notebooks/analysis.ipynb` notebook will merge both CSVs and produce the comparison charts for the paper.

---

## 7. Download Results Locally

The benchmark results live on the harness VM under `~/avva/results/`. This
includes per-CVE JSONL logs, the run CSV, and `server_metrics/` Prometheus
snapshots. Download them before deleting the VM.

From your local machine, confirm `gcloud` is configured for the project that
owns the harness VM, then set the same zone/name variables you used to create
the VM:

```bash
gcloud config get-value project
export ZONE=us-west1-c
export HARNESS_VM_NAME=avva-harness
```

Option A: copy the whole results directory directly:

```bash
mkdir -p results_from_vm
gcloud compute scp \
    --zone="$ZONE" \
    --recurse \
    "$HARNESS_VM_NAME:~/avva/results" \
    results_from_vm/
```

Option B: create a compressed archive on the harness VM, then download it:

```bash
gcloud compute ssh "$HARNESS_VM_NAME" \
    --zone="$ZONE" \
    --command='cd ~/avva && tar -czf avva-results.tgz results'

gcloud compute scp \
    --zone="$ZONE" \
    "$HARNESS_VM_NAME:~/avva/avva-results.tgz" \
    .

tar -xzf avva-results.tgz
```

To inspect raw telemetry locally:

```bash
ls results/baseline results/optimized
jq 'select(.event=="verdict")' results/baseline/run_*.jsonl
jq 'select(.event=="sandbox_exec_complete") | {cve_id, iteration, exit_code, stdout, setup_error}' \
    results/baseline/run_*.jsonl
ls results/baseline/server_metrics
head -40 results/baseline/server_metrics/metrics_index.jsonl
```

To regenerate CSVs locally after downloading:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/analyze_results.py \
    --results results/baseline \
    --label baseline \
    --csv results/baseline.csv

python scripts/analyze_results.py \
    --results results/optimized \
    --label optimized \
    --csv results/optimized.csv
```

Then open `notebooks/analysis.ipynb` locally and run all cells.

---

## Teardown

Stop the TPU VM (it bills by the minute even when idle):

```bash
gcloud compute tpus tpu-vm delete "$TPU_NAME" \
    --zone="$ZONE" \
    --quiet
```

Stop the harness VM:

```bash
gcloud compute instances delete "$HARNESS_VM_NAME" \
    --zone="$ZONE" \
    --quiet
```
