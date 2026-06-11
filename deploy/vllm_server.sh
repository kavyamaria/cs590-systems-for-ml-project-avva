#!/usr/bin/env bash
# Launch the vLLM inference server for AVVA benchmarking.
#
# Run this on the GCP VM (or TPU VM) that will serve the model.
# The harness VM connects to it via AVVA_BASE_URL=http://<this VM's IP>:8000/v1
#
# Usage:
#   ./deploy/vllm_server.sh baseline    # no prefix caching  (condition A)
#   ./deploy/vllm_server.sh optimized   # with prefix caching (condition B)
#   ./deploy/vllm_server.sh baseline --model qwen-coder-7b
#   ./deploy/vllm_server.sh optimized --model qwen3-30b-a3b
#
# The two conditions differ by the explicit prefix-caching flag so any TTFT
# difference is attributable to caching. vLLM V1 may enable prefix caching by
# default, so the baseline must pass --no-enable-prefix-caching explicitly.

set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 {baseline|optimized} [options]

Conditions:
  baseline               Launch with --no-enable-prefix-caching (control condition)
  optimized              Launch with --enable-prefix-caching

Options:
  --model MODEL          Model ID or alias. Supported aliases:
                           llama-3b       -> meta-llama/Llama-3.2-3B-Instruct
                           qwen-coder-7b  -> Qwen/Qwen2.5-Coder-7B-Instruct
                           qwen3-30b-a3b  -> Qwen/Qwen3-30B-A3B
  --tp-size N            Tensor parallel size. Defaults by model.
  --max-model-len N      Maximum context length. Default: 8192, or 4096 for
                         Qwen3-30B-A3B unless overridden.
  -h, --help             Show this help.

Environment overrides:
  AVVA_MODEL, TP_SIZE, MAX_MODEL_LEN, AVVA_PORT, AVVA_HF_HOME, HF_HOME
EOF
}

CONDITION=""
MODEL_ARG=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        baseline|optimized)
            if [ -n "$CONDITION" ]; then
                echo "Error: condition already set to '$CONDITION'" >&2
                usage
                exit 1
            fi
            CONDITION="$1"
            shift
            ;;
        --model)
            MODEL_ARG="${2:-}"
            if [ -z "$MODEL_ARG" ]; then
                echo "Error: --model requires a value" >&2
                exit 1
            fi
            shift 2
            ;;
        --model=*)
            MODEL_ARG="${1#--model=}"
            shift
            ;;
        --tp-size)
            export TP_SIZE="${2:-}"
            if [ -z "$TP_SIZE" ]; then
                echo "Error: --tp-size requires a value" >&2
                exit 1
            fi
            shift 2
            ;;
        --tp-size=*)
            export TP_SIZE="${1#--tp-size=}"
            shift
            ;;
        --max-model-len)
            export MAX_MODEL_LEN="${2:-}"
            if [ -z "$MAX_MODEL_LEN" ]; then
                echo "Error: --max-model-len requires a value" >&2
                exit 1
            fi
            shift 2
            ;;
        --max-model-len=*)
            export MAX_MODEL_LEN="${1#--max-model-len=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument '$1'" >&2
            usage
            exit 1
            ;;
    esac
done

if [ -z "$CONDITION" ]; then
    usage
    exit 1
fi

resolve_model() {
    case "$1" in
        llama|llama-3b|llama-3.2-3b)
            echo "meta-llama/Llama-3.2-3B-Instruct"
            ;;
        qwen|qwen-coder|qwen-coder-7b|qwen2.5-coder-7b)
            echo "Qwen/Qwen2.5-Coder-7B-Instruct"
            ;;
        qwen3|qwen3-30b|qwen3-30b-a3b|qwen-3-30b-a3b)
            echo "Qwen/Qwen3-30B-A3B"
            ;;
        *)
            echo "$1"
            ;;
    esac
}

# ── Configuration ─────────────────────────────────────────────────────────────
# Models:
#   - Llama 3.2 3B Instruct (current default): head_dim=128, compatible with the
#     vllm-tpu 0.10.1.1 Pallas kernels used for the benchmark.
#   - Qwen2.5-Coder 7B Instruct: code-specialized candidate for vulnerability
#     reproduction. Use v5litepod-4 / TP_SIZE=4 for room for BF16 weights plus
#     KV cache at the benchmark context length.
#   - Qwen3 30B-A3B: larger MoE candidate. Use v5litepod-4 / TP_SIZE=4 and
#     start with MAX_MODEL_LEN=4096 because BF16 weights plus KV cache are tight
#     on 4 v5e chips. Increase to 8192 only after a successful smoke deploy.
#     This model is MoE, so enable expert parallelism by default.
#   - Gemma 4 E4B was the intended model, but is blocked in this vllm-tpu package
#     because Gemma uses head_dim=256. Keep Gemma overrides only for future reruns.
MODEL="$(resolve_model "${MODEL_ARG:-${AVVA_MODEL:-meta-llama/Llama-3.2-3B-Instruct}}")"
PORT="${AVVA_PORT:-8000}"
HOST="0.0.0.0"

# Hugging Face model cache. Large models such as Qwen3-30B-A3B download tens of
# GB of weight shards, so point AVVA_HF_HOME/HF_HOME at a large mounted disk on
# TPU VMs with small boot disks.
export HF_HOME="${AVVA_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"

# Tensor parallelism: set to the number of TPU chips (or GPUs) available.
# Automatically set TP size based on the model if TP_SIZE is not specified.
if [ -z "${TP_SIZE:-}" ]; then
    if [[ "$MODEL" == "Qwen/Qwen2.5-Coder-7B-Instruct" ]]; then
        TENSOR_PARALLEL_SIZE=4
    elif [[ "$MODEL" == "Qwen/Qwen3-30B-A3B" ]]; then
        TENSOR_PARALLEL_SIZE=4
    elif [[ "$MODEL" == *"31B"* || "$MODEL" == *"32B"* ]]; then
        TENSOR_PARALLEL_SIZE=4
    else
        TENSOR_PARALLEL_SIZE=1
    fi
else
    TENSOR_PARALLEL_SIZE="$TP_SIZE"
fi

# Maximum context length. The reflection loop grows the context each turn.
# 8192 tokens is sufficient for 5 reflection turns on smaller models. Qwen3
# 30B-A3B is memory-tight on v5litepod-4, so default it to 4096 unless the user
# explicitly sets MAX_MODEL_LEN or passes --max-model-len.
if [ -z "${MAX_MODEL_LEN:-}" ]; then
    if [[ "$MODEL" == "Qwen/Qwen3-30B-A3B" ]]; then
        MAX_MODEL_LEN=4096
    else
        MAX_MODEL_LEN=8192
    fi
fi

# ── Common vLLM arguments ─────────────────────────────────────────────────────
COMMON_ARGS=(
    --model              "$MODEL"
    --host               "$HOST"
    --port               "$PORT"
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --max-model-len      "$MAX_MODEL_LEN"
    --dtype              bfloat16
    --trust-remote-code          # required for some Gemma variants
    --limit-mm-per-prompt '{"image": 0}'  # text-only benchmark; skips SigLIP encoder precompilation
)

if [[ "$MODEL" == "Qwen/Qwen3-30B-A3B" ]]; then
    COMMON_ARGS+=(--enable-expert-parallel)
    EXTRA_FLAGS_LABEL=" --enable-expert-parallel"
else
    EXTRA_FLAGS_LABEL=""
fi

# vLLM <=0.10.x validates rope_scaling by looking for 'rope_type' at the top level,
# but Gemma 4 uses a nested format {attention_type: {rope_type: ...}} inside text_config.
# Patch this only for explicit Gemma runs.
if [[ "$MODEL" == *"gemma"* || "$MODEL" == *"Gemma"* ]]; then
python3 - << 'PATCH_EOF'
import vllm.transformers_utils.config as m
f = m.__file__
with open(f) as fh:
    src = fh.read()
old = '''    if "rope_type" not in rope_scaling:
        raise ValueError("rope_scaling should have a 'rope_type' key")'''
new = '''    if "rope_type" not in rope_scaling:
        if all(isinstance(v, dict) for v in rope_scaling.values()):
            for sub in rope_scaling.values():
                patch_rope_scaling_dict(sub)
            return
        raise ValueError("rope_scaling should have a 'rope_type' key")'''
if old in src and new not in src:
    with open(f, 'w') as fh:
        fh.write(src.replace(old, new))
    print("Patched vLLM rope_scaling validator for Gemma 4 nested format")
else:
    print("vLLM rope_scaling validator already patched or pattern not found")
PATCH_EOF
fi

# Some vllm-tpu environments have been observed with incompatible torch and
# torch_xla versions. moe_pallas.py does a top-level torch_xla import that can
# crash during import before the server starts. With the documented torch==2.8.0
# and torch_xla==2.8.0 install, this import succeeds. If it does not, swallow the
# import-time failure so non-MoE models can still start; MoE models such as
# Qwen3-30B-A3B may still require the documented version fix to run correctly.
python3 - << 'PATCH_EOF'
import site, os
candidates = site.getsitepackages() + [site.getusersitepackages()]
paths = [
    os.path.join(sp, 'vllm', 'model_executor', 'layers', 'fused_moe', 'moe_pallas.py')
    for sp in candidates
]
matches = [path for path in paths if os.path.exists(path)]
if not matches:
    print("moe_pallas.py not found; skipping torch_xla import patch")
    raise SystemExit(0)
f = matches[0]
with open(f) as fh:
    src = fh.read()
old = 'import torch_xla.experimental.custom_kernel  # noqa: F401'
new = ('try:\n'
       '    import torch_xla.experimental.custom_kernel  # noqa: F401\n'
       'except (ImportError, Exception):\n'
       '    pass')
if old in src and new not in src:
    with open(f, 'w') as fh:
        fh.write(src.replace(old, new))
    print("Patched moe_pallas.py torch_xla import for torch/torch_xla version mismatch")
else:
    print("moe_pallas.py already patched or pattern not found")
PATCH_EOF


# ── Launch ────────────────────────────────────────────────────────────────────
case "$CONDITION" in
    baseline)
        echo "==> Starting vLLM [BASELINE] — prefix caching explicitly disabled"
        echo "    Model:  $MODEL"
        echo "    TP:     $TENSOR_PARALLEL_SIZE"
        echo "    Port:   $PORT"
        echo "    HF_HOME: $HF_HOME"
        echo "    Metrics: http://$HOST:$PORT/metrics"
        echo "    Flags:  --no-enable-prefix-caching${EXTRA_FLAGS_LABEL}"
        echo ""
        python -m vllm.entrypoints.openai.api_server "${COMMON_ARGS[@]}" \
            --no-enable-prefix-caching
        ;;

    optimized)
        echo "==> Starting vLLM [OPTIMIZED] — with prefix caching"
        echo "    Model:  $MODEL"
        echo "    TP:     $TENSOR_PARALLEL_SIZE"
        echo "    Port:   $PORT"
        echo "    HF_HOME: $HF_HOME"
        echo "    Metrics: http://$HOST:$PORT/metrics"
        echo "    Flags:  --enable-prefix-caching${EXTRA_FLAGS_LABEL}"
        echo ""
        python -m vllm.entrypoints.openai.api_server "${COMMON_ARGS[@]}" \
            --enable-prefix-caching
        ;;

esac
