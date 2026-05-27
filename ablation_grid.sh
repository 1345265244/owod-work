#!/usr/bin/env bash
# Grid ablation: USE_SIM_FOR_NC_LABEL x REG_AUG x OBJ_THRESH x LOSS_KNOWN_IOUS
#   2 x 2 x 3 x 3 = 36 runs (sequential). Override with env vars below.
#
# Usage:
#   ./ablation_grid.sh
#   DRY_RUN=1 ./ablation_grid.sh          # print commands only
#   BENCHMARK=M-OWODB NUM_GPUS=4 ./ablation_grid.sh
#
# Wait until GPUs look idle (someone else may be using the machine):
#   WAIT_FOR_GPU=1 ./ablation_grid.sh     # default: wait before starting grid
#   WAIT_FOR_GPU=0 ./ablation_grid.sh     # start immediately
#   GPU_WAIT_INTERVAL_SEC=5 MIN_FREE_GPU_MEM_MB=15360 MAX_GPU_UTIL_PCT=10 ...  (15360 MiB ≈ 15 GiB/卡)
#
# Optional env (defaults favor throughput on a healthy single-node box; tighten for flaky Docker/IB):
#   TORCH_DISTRIBUTED_DEBUG=DETAIL
#   NCCL_SHM_DISABLE=1
#   NCCL_P2P_DISABLE=1
# If NCCL fails with ncclSystemError at barrier, do NOT set NCCL_SOCKET_IFNAME=lo; try unset or e.g. eth0.
# Docker: increase shared memory if needed: --shm-size=2g (or set NCCL_SHM_DISABLE=1 as fallback).
#
set -euo pipefail
cd "$(dirname "$0")"

BENCHMARK="${BENCHMARK:-M-OWODB}"
NUM_GPUS="${NUM_GPUS:-4}"
DRY_RUN="${DRY_RUN:-0}"
ABLATION_ROOT="${ABLATION_ROOT:-ablation}"

# train_net.py rewrites single-node tcp/auto dist URLs to file:// (avoids Gloo TCP bugs).
DIST_URL="${DIST_URL:-auto}"

# Poll nvidia-smi until GPUs 0..NUM_GPUS-1 look free, then run the whole grid once.
WAIT_FOR_GPU="${WAIT_FOR_GPU:-1}"
GPU_WAIT_INTERVAL_SEC="${GPU_WAIT_INTERVAL_SEC:-20}"
# Each used GPU must have at least this much free VRAM (MiB) and utilization <= threshold. Default: 15 GiB/卡.
MIN_FREE_GPU_MEM_MB="${MIN_FREE_GPU_MEM_MB:-15360}"
MAX_GPU_UTIL_PCT="${MAX_GPU_UTIL_PCT:-15}"

if [[ -n "${TORCH_DISTRIBUTED_DEBUG:-}" ]]; then
  export TORCH_DISTRIBUTED_DEBUG
fi
# Default on: tiny /dev/shm in Docker breaks NCCL barrier (ncclSystemError). Opt out: NCCL_SHM_DISABLE=0
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
# Let NCCL pick the interface unless you set this (forcing lo often breaks barrier with ncclSystemError).
if [[ -n "${NCCL_SOCKET_IFNAME:-}" ]]; then
  export NCCL_SOCKET_IFNAME
fi
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
# In Docker, P2P sometimes breaks collectives; train_net also sets this when /.dockerenv exists.
if [[ -f /.dockerenv ]]; then
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
elif [[ -n "${NCCL_P2P_DISABLE:-}" ]]; then
  export NCCL_P2P_DISABLE
fi
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# Return 0 if GPU index $1 has enough free memory (MiB) and low utilization (%).
_gpu_idle_ok() {
  local idx="$1"
  local min_free="$2"
  local max_util="$3"
  local line free_mb util
  if ! command -v nvidia-smi &>/dev/null; then
    return 0
  fi
  line="$(nvidia-smi -i "${idx}" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1)" || return 1
  [[ -z "${line}" ]] && return 1
  free_mb="$(echo "${line}" | awk -F',' '{gsub(/ /,"",$1); print $1}')"
  util="$(echo "${line}" | awk -F',' '{gsub(/ /,"",$2); gsub(/%/,"",$2); print $2}')"
  [[ -n "${free_mb}" && -n "${util}" ]] || return 1
  [[ "${free_mb}" =~ ^[0-9]+$ && "${util}" =~ ^[0-9]+$ ]] || return 1
  if (( free_mb < min_free )); then
    return 1
  fi
  if (( util > max_util )); then
    return 1
  fi
  return 0
}

wait_for_gpus_idle() {
  local ng="$1"
  local interval="$2"
  local min_free="$3"
  local max_util="$4"
  local i
  if ! command -v nvidia-smi &>/dev/null; then
    echo "[GPU wait] nvidia-smi not found, skip wait."
    return 0
  fi
  echo "[GPU wait] polling every ${interval}s: GPUs 0..$((ng - 1)) need free>=${min_free}MiB util<=${max_util}%"
  while true; do
    local all_ok=1
    for ((i = 0; i < ng; i++)); do
      if ! _gpu_idle_ok "${i}" "${min_free}" "${max_util}"; then
        all_ok=0
        break
      fi
    done
    if (( all_ok )); then
      echo "[GPU wait] idle at $(date '+%F %T'), starting ablation_grid."
      return 0
    fi
    echo "[GPU wait] $(date '+%T') busy, sleep ${interval}s ..."
    sleep "${interval}"
  done
}

# Args: tag, use_sim, reg_aug, obj_t, lk
# Each run gets its own OUTPUT_DIR under the run folder so checkpoints/logs are not overwritten.
run_one() {
  local tag="$1"
  local use_sim="$2"
  local reg_aug="$3"
  local obj_t="$4"
  local lk="$5"

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] ${tag}"
    echo "  python train_net.py --num-gpus ${NUM_GPUS} --dist-url ${DIST_URL} --task ${BENCHMARK}/t1 --config-file configs/${BENCHMARK}/t1.yaml OUTPUT_DIR <RUN_DIR>/output MODEL.USE_SIM_FOR_NC_LABEL ${use_sim} MODEL.REG_AUG ${reg_aug} MODEL.OBJ_THRESH ${obj_t} MODEL.LOSS_KNOWN_IOUS ${lk}"
    return 0
  fi

  mkdir -p "${ABLATION_ROOT}"
  local RUN_ID
  RUN_ID="$(date +%Y%m%d-%H%M%S)"
  local RUN_DIR="${ABLATION_ROOT}/${tag}_${RUN_ID}"
  local OUT_DIR="${RUN_DIR}/output"
  mkdir -p "${RUN_DIR}" "${OUT_DIR}"

  local train_cmd
  train_cmd="python train_net.py --num-gpus ${NUM_GPUS} --dist-url ${DIST_URL} --task ${BENCHMARK}/t1 --config-file configs/${BENCHMARK}/t1.yaml OUTPUT_DIR ${OUT_DIR} MODEL.USE_SIM_FOR_NC_LABEL ${use_sim} MODEL.REG_AUG ${reg_aug} MODEL.OBJ_THRESH ${obj_t} MODEL.LOSS_KNOWN_IOUS ${lk}"

  {
    echo "#!/usr/bin/env bash"
    echo "# Auto-generated by ablation_grid.sh"
    echo "cd $(pwd)"
    echo "${train_cmd}"
  } > "${RUN_DIR}/command.sh"
  chmod +x "${RUN_DIR}/command.sh"

  eval "${train_cmd}" 2>&1 | tee "${RUN_DIR}/log.txt"

  if [[ -f "${OUT_DIR}/config.yaml" ]]; then
    cp "${OUT_DIR}/config.yaml" "${RUN_DIR}/config.yaml"
  fi
}

# --- optional: wait for GPU before entire grid ---
if [[ "${DRY_RUN}" != "1" && "${WAIT_FOR_GPU}" == "1" ]]; then
  wait_for_gpus_idle "${NUM_GPUS}" "${GPU_WAIT_INTERVAL_SEC}" "${MIN_FREE_GPU_MEM_MB}" "${MAX_GPU_UTIL_PCT}"
fi

# --- grid ---
USE_SIM_VALUES=(True False)
REG_AUG_VALUES=(True False)
OBJ_THRESH_VALUES=(0 0.1 0.2)
LOSS_IOU_VALUES=(0 0.5 1)

TOTAL_RUNS=$((${#USE_SIM_VALUES[@]} * ${#REG_AUG_VALUES[@]} * ${#OBJ_THRESH_VALUES[@]} * ${#LOSS_IOU_VALUES[@]}))

run_idx=0
for use_sim in "${USE_SIM_VALUES[@]}"; do
  for reg_aug in "${REG_AUG_VALUES[@]}"; do
    for obj_t in "${OBJ_THRESH_VALUES[@]}"; do
      for lk in "${LOSS_IOU_VALUES[@]}"; do
        run_idx=$((run_idx + 1))
        # filesystem-safe tag (no '=' ':' spaces)
        obj_s="${obj_t//./p}"
        lk_s="${lk//./p}"
        tag="grid_USESIM${use_sim}_REGAUG${reg_aug}_OBJ${obj_s}_LK${lk_s}"

        echo "========== [${run_idx}/${TOTAL_RUNS}] ${tag} =========="
        run_one "${tag}" "${use_sim}" "${reg_aug}" "${obj_t}" "${lk}"
      done
    done
  done
done

echo "Done. Total runs: ${run_idx}"
