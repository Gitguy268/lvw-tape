# source env.sh: venv and caches inside the project; TMPDIR stays on the Mac (exFAT has no unix sockets)
D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export HF_HOME="$D/.cache/hf" UV_CACHE_DIR="$D/.cache/uv" PYTORCH_ENABLE_MPS_FALLBACK=1
export PATH="$D/.venv/bin:$PATH"
