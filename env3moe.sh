# Source before running anything in vctx: isolates the uv venv from ~/.local and the system cuDNN.
# Defaults: venvs in ./.venvs/{vctx,vctx3}, weights in ./models/<name>. Override with VCTX_VENVS / VCTX_MODELS.
VCTX_HOME=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
SP=${VCTX_VENVS:-$VCTX_HOME/.venvs}/vctx3/lib/python3.10/site-packages/nvidia
export LD_LIBRARY_PATH=$SP/cudnn/lib:$SP/cublas/lib:$SP/cuda_runtime/lib:$SP/nccl/lib:${LD_LIBRARY_PATH}
export PY=${VCTX_VENVS:-$VCTX_HOME/.venvs}/vctx3/bin/python
export VCTX_FAMILY=qwen3vlmoe VCTX_MODEL=${VCTX_MODELS:-$VCTX_HOME/models}/Qwen3-VL-30B-A3B-Thinking
export VCTX_ASSIST_PREFIX='<think>\n\n</think>\n\n' VCTX_TEST_SUFFIX=_30b_thinking
