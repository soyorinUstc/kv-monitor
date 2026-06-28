#!/bin/bash
# KV Monitor — one-command setup script
# Usage: bash setup.sh
set -euo pipefail
echo "=== KV Monitor Setup ==="

# Install uv if missing
if ! command -v uv &>/dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Create venv + install
echo "Creating venv..."
uv venv --python 3.12
source .venv/bin/activate
echo "Installing kv_monitor + vLLM + cupy..."
uv pip install -e ".[server,benchmark]"
uv pip install vllm

# Check GPU
echo "GPU check..."
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Devices: {torch.cuda.device_count()}')" 2>/dev/null || echo "No GPU / torch not available"

# Check model cache
MODEL_DIR="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
if [ -d "$MODEL_DIR" ]; then
    echo "Model Qwen2.5-0.5B already cached"
else
    echo "Downloading Qwen2.5-0.5B..."
    export HF_ENDPOINT=https://hf-mirror.com
    python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
fi

# Generate local prompts
echo "Generating benchmark prompts..."
python benchmark/gen_local_prompts.py --count 100 --min-tokens 500

# Run tests
echo "Running tests..."
python -m pytest tests/ -q

echo "=== Setup complete ==="
echo "Next: bash run_all_eval.sh"
