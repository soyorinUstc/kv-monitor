# Server deployment quick start

# 1. clone
git clone <repo-url> kv_monitor && cd kv_monitor

# 2. install uv
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env

# 3. venv + install all (kv_monitor + vllm + cupy)
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[server,dev]"
uv pip install vllm

# 4. download model
export HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))"

# 5. unit tests
python -m pytest tests/ -v

# 6. simulate + CUDA
python -m kv_monitor simulate --blocks 512 --layers 4 --steps 40 --with-migration --with-allocator

# 7. vLLM + monitor
# terminal A:
bash run_vllm_server.sh

# terminal B:
.venv/bin/python -m kv_monitor monitor --metrics-url http://localhost:8000/metrics --layers 24 --snapshot-seconds 2 --with-migration --with-allocator

# terminal C:
curl -s http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","prompt":"Hello","max_tokens":200}'
