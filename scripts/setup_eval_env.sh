#!/bin/bash
# 在 Linux + NVIDIA 显卡的机器上搭评测环境（E0 用）。
# 所有下载都落在项目目录里，不写全局环境，也不动 ~/.cache。
#
#   bash scripts/setup_eval_env.sh              # 驱动低于 R580（默认）：vLLM 0.32.0 的 CUDA 12.9 构建
#   bash scripts/setup_eval_env.sh --latest     # 驱动在 R580 以上：vLLM 最新版（CUDA 13.0 构建）
#
# 驱动版本看 nvidia-smi 右上角的 CUDA Version：12.x 用默认，13.x 用 --latest。
# 前提：已安装 conda，nvidia-smi 可用。
set -euo pipefail

VARIANT=cu129
MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple
CONDA_CHANNEL=https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
while [[ $# -gt 0 ]]; do
  case "$1" in
    --latest) VARIANT=latest; shift ;;
    --cu129) VARIANT=cu129; shift ;;
    --mirror) MIRROR="$2"; shift 2 ;;
    --conda-channel) CONDA_CHANNEL="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "未知参数：$1（用 --help 查看用法）" >&2; exit 2 ;;
  esac
done

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v conda >/dev/null 2>&1; then
  echo "找不到 conda。先安装 miniconda 或 anaconda。" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$PROJECT_DIR/cache/conda-pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PROJECT_DIR/cache/pip}"
mkdir -p "$PROJECT_DIR"/cache/{huggingface,torch,triton,vllm,flashinfer} \
         "$PROJECT_DIR"/data/raw "$PROJECT_DIR"/results/{figures,metrics} "$PROJECT_DIR"/logs

if [[ ! -x "$PROJECT_DIR/env/bin/python" ]]; then
  echo "== 创建 conda 环境：$PROJECT_DIR/env"
  conda create -y -q -p "$PROJECT_DIR/env" python=3.12 pip --override-channels -c "$CONDA_CHANNEL"
fi
conda activate "$PROJECT_DIR/env"

# 环境自己的激活脚本：激活时把缓存和镜像指向项目目录（bash 和 fish 各一份）。
ACT="$PROJECT_DIR/env/etc/conda/activate.d"
DEACT="$PROJECT_DIR/env/etc/conda/deactivate.d"
mkdir -p "$ACT" "$DEACT"
cat > "$ACT/mfmc-env.sh" <<'SH'
# 本项目的环境变量。所有缓存都放在项目目录里，不写用户的全局缓存。
# 项目目录是环境目录的上一级。
export MFMC_ROOT="$(dirname "$CONDA_PREFIX")"
export CONDA_PKGS_DIRS="$MFMC_ROOT/cache/conda-pkgs"
export PIP_CACHE_DIR="$MFMC_ROOT/cache/pip"
export HF_HOME="$MFMC_ROOT/cache/huggingface"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export TORCH_HOME="$MFMC_ROOT/cache/torch"
export TRITON_CACHE_DIR="$MFMC_ROOT/cache/triton"
export VLLM_CACHE_ROOT="$MFMC_ROOT/cache/vllm"
# FlashInfer 的缓存目录是 "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer"，默认在家目录下。
export FLASHINFER_WORKSPACE_BASE="$MFMC_ROOT/cache/flashinfer"
export TOKENIZERS_PARALLELISM=false
# FlashInfer 会用系统的 nvcc 现场编译采样内核；老版本的 nvcc（如 12.4）不认识它用的编译选项，
# vLLM 启动时就会报 "Ninja build failed"。评测只用 loglikelihood，用不到这个采样器，关掉即可。
export VLLM_USE_FLASHINFER_SAMPLER=0
SH
cat > "$ACT/mfmc-env.fish" <<'FISH'
# 本项目的环境变量。所有缓存都放在项目目录里，不写用户的全局缓存。
# 项目目录是环境目录的上一级。
set -gx MFMC_ROOT (dirname $CONDA_PREFIX)
set -gx CONDA_PKGS_DIRS $MFMC_ROOT/cache/conda-pkgs
set -gx PIP_CACHE_DIR $MFMC_ROOT/cache/pip
set -gx HF_HOME $MFMC_ROOT/cache/huggingface
set -gx HF_ENDPOINT https://hf-mirror.com
set -gx HF_HUB_DISABLE_XET 1
set -gx TORCH_HOME $MFMC_ROOT/cache/torch
set -gx TRITON_CACHE_DIR $MFMC_ROOT/cache/triton
set -gx VLLM_CACHE_ROOT $MFMC_ROOT/cache/vllm
# FlashInfer 的缓存目录是 "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer"，默认在家目录下。
set -gx FLASHINFER_WORKSPACE_BASE $MFMC_ROOT/cache/flashinfer
set -gx TOKENIZERS_PARALLELISM false
# FlashInfer 会用系统的 nvcc 现场编译采样内核；老版本的 nvcc（如 12.4）不认识它用的编译选项，
# vLLM 启动时就会报 "Ninja build failed"。评测只用 loglikelihood，用不到这个采样器，关掉即可。
set -gx VLLM_USE_FLASHINFER_SAMPLER 0
FISH
VARS="MFMC_ROOT CONDA_PKGS_DIRS PIP_CACHE_DIR HF_HOME HF_ENDPOINT HF_HUB_DISABLE_XET TORCH_HOME TRITON_CACHE_DIR VLLM_CACHE_ROOT FLASHINFER_WORKSPACE_BASE TOKENIZERS_PARALLELISM VLLM_USE_FLASHINFER_SAMPLER"
printf '# 退出环境时撤销上面设置的变量。\nfor v in %s; do unset "$v"; done\n' "$VARS" > "$DEACT/mfmc-env.sh"
printf '# 退出环境时撤销上面设置的变量。\nfor v in %s; set -e $v; end\n' "$VARS" > "$DEACT/mfmc-env.fish"
# 让当前这次运行也带上这些变量。
# shellcheck disable=SC1090
source "$ACT/mfmc-env.sh"

export PIP_PROGRESS_BAR=off
echo "== 安装评测栈（$VARIANT）"
if [[ "$VARIANT" == cu129 ]]; then
  # vLLM 从 0.33 起只有 CUDA 13.0 构建，老驱动要用 0.32.0 的 CUDA 12.9 构建，索引在 vLLM 自己的 wheel 服务器上。
  pip install -r "$PROJECT_DIR/requirements-eval-cu129.txt" \
    --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    -i "$MIRROR"
else
  pip install -r "$PROJECT_DIR/requirements-eval.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    -i "$MIRROR"
fi

echo "== 检查"
python - <<'PY'
import torch, vllm, lm_eval, transformers
ok, name = torch.cuda.is_available(), torch.cuda.get_device_name(0)
print(f"torch {torch.__version__}（CUDA {torch.version.cuda}）| GPU 可用：{ok} | {name}")
print(f"vllm {vllm.__version__} | lm_eval {lm_eval.__version__} | transformers {transformers.__version__}")
if not ok:
    raise SystemExit("torch 看不到 GPU：检查驱动版本和 nvidia-smi")
PY
echo
echo "完成。以后每次使用："
echo "  conda activate $PROJECT_DIR/env"
echo "  cd $PROJECT_DIR && python -m src.mfmc.collect run --model qwen2.5-0.5b --backend vllm --limit 2"
