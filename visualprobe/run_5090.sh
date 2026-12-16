#!/usr/bin/env bash
# Local, single-node VisualProbe run. Launch from the repository root.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo 'Usage: bash visualprobe/run_5090.sh MODEL VISUALPROBE BENCHMARK_MANIFEST WORK' >&2
    exit 2
fi
workers=${WORKERS:-2}
case "$workers" in 1|2|4) ;; *) echo 'WORKERS must be 1, 2 or 4' >&2; exit 2 ;; esac
model=$1
dataset=$2
manifest=$3
work=$4
[[ -d "$model" && -f "$dataset/train.json" && -f "$manifest" ]] || {
    echo 'Check the model snapshot, VisualProbe directory and benchmark manifest.' >&2
    exit 2
}
mkdir -p "$work"
work=$(cd "$work" && pwd -P)
cache="$work/cache"
mkdir -p "$cache"/{tmp,hf,torch,xdg,triton,cuda,inductor}
export TMPDIR="$cache/tmp" TMP="$cache/tmp" TEMP="$cache/tmp"
export HF_HOME="$cache/hf" TORCH_HOME="$cache/torch" XDG_CACHE_HOME="$cache/xdg"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Conservative transport settings used on the reference workstation. Override per host.
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1} NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
exec 9>"$work/launcher.lock"
flock -n 9 || { echo 'Another launcher is using this directory.' >&2; exit 1; }
phase=prepare
trap 'code=$?; printf "%s %s\n" "$phase" "$code" >"$work/exit.partial"; mv "$work/exit.partial" "$work/exit"' EXIT
printf 'running\n' >"$work/exit"
python -u -m visualprobe.prepare "$dataset" "$manifest" "$work" 2>&1 | tee -a "$work/prepare.log"
phase=train_and_evaluate
python -u -m torch.distributed.run --standalone --nproc-per-node="$workers" -m visualprobe.train "$work" --model "$model" 2>&1 | tee -a "$work/train.log"
phase=report
python -u -m visualprobe.report "$work" 2>&1 | tee -a "$work/report.log"
phase=complete
