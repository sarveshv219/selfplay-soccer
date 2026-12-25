#!/bin/bash
# =============================================================================
# joga launcher — USC CARC Discovery. Adapted from vibe's workflows/carc/train.sh:
# mjlab is pure pip wheels -> no container, a uv venv on /scratch1 + sbatch.
# joga has no git remote, so the code travels by rsync (push) and the env is
# rebuilt from uv.lock (setup). Run scout.py first to pick the gpu ask.
#
#   push    bash workflows/carc/train.sh push [--dry-run]
#           LOCAL. rsync the working tree -> $CARC_USER@$CARC_HOST:/scratch1/<user>/joga
#           (no .venv / logs). Re-run after every code change.
#
#   setup   bash workflows/carc/train.sh setup
#           On a CARC COMPUTE node (salloc), once per uv.lock change.
#
#   bench   bash workflows/carc/train.sh bench [-g l40s] [--dry-run] [-- <joga-bench flags>]
#           1 h job: env-steps/s and GPU memory vs num_envs on that card.
#
#   submit  bash workflows/carc/train.sh submit [-g l40s] [-t 48] [-e 16384] [-i 30000] \
#               [-l tensorboard|wandb] [--dry-run] -- <TASK> <RUN_NAME> [OVR...]
#           One job, one GPU, one run.
#
#   sweep   bash workflows/carc/train.sh sweep [same flags] --manifest runs.tsv
#           Job array, 1 GPU per manifest line:  TASK RUN_NAME [OVR...]
#           OVR may repeat a flag (e.g. --env.scene.num-envs 16384); the last wins.
#
#   pull    bash workflows/carc/train.sh pull [--dry-run]
#           LOCAL. rsync logs/rsl_rl and logs/slurm back (never deletes locally).
#
#   run / run-array / run-bench are internal (executed inside the allocation).
# =============================================================================

set -euo pipefail

ROOT=${CARC_ROOT:-/scratch1/$USER}   # override for local --dry-run testing
JOGA=$ROOT/joga
VENV=$ROOT/venvs/joga
SELF=$JOGA/workflows/carc/train.sh
WARP_CACHE=$ROOT/cache/warp
CARC_HOST=${CARC_HOST:-discovery.usc.edu}
CARC_USER=${CARC_USER:-$USER}

WANDB_PROJECT=${WANDB_PROJECT:-joga}

# Per-GPU asks, as vibe measured: sim + PPO live on the GPU, the host side is one
# python process. Billing: CPU x1 + Mem(GB) x0.25 + l40s x8 per hour.
CPUS_PER_GPU=4
MEM_GB_PER_GPU=24

# 16384 envs = Joga Table I (vibe's 4096 default was tuned for its own task).
DEF_GPU=l40s DEF_HOURS=48 DEF_ENVS=16384 DEF_ITERS=30000 DEF_PART=gpu DEF_LOGGER=tensorboard

# =============================================================================
# option parsing
# =============================================================================
GPU=$DEF_GPU HOURS=$DEF_HOURS ENVS=$DEF_ENVS ITERS=$DEF_ITERS PART=$DEF_PART
LOGGER=$DEF_LOGGER MANIFEST="" DRY=0 ACCOUNT=${SBATCH_ACCOUNT:-} RUN_ARGS=()

parse_opts() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -A) ACCOUNT=$2; shift 2 ;;
            -g) GPU=$2; shift 2 ;;
            -t) HOURS=$2; shift 2 ;;
            -e) ENVS=$2; shift 2 ;;
            -i) ITERS=$2; shift 2 ;;
            -p) PART=$2; shift 2 ;;
            -l) LOGGER=$2; shift 2 ;;
            --manifest) MANIFEST=$2; shift 2 ;;
            --dry-run) DRY=1; shift ;;
            --) shift; RUN_ARGS=("$@"); return ;;
            *) echo "[fatal] unknown option: $1"; exit 2 ;;
        esac
    done
}

# =============================================================================
# push / pull — LOCAL
# =============================================================================
local_root() { cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd; }

maybe() { if [[ $DRY = 1 ]]; then echo "[dry-run] $*"; else "$@"; fi; }

mode_push() {
    parse_opts "$@"
    local here; here=$(local_root)
    # --delete mirrors the code; excluded paths (venv, logs, caches) are never
    # deleted on the remote, so cluster checkpoints survive a push.
    maybe rsync -avh --delete \
        --exclude .venv --exclude logs --exclude wandb --exclude __pycache__ \
        --exclude .pytest_cache --exclude .ruff_cache --exclude graphify-out \
        --exclude '*.egg-info' \
        "$here/" "$CARC_USER@$CARC_HOST:/scratch1/$CARC_USER/joga/"
    echo "[push] done. On CARC: cd /scratch1/$CARC_USER/joga && bash workflows/carc/train.sh setup  (compute node, once per uv.lock change)"
}

mode_pull() {
    parse_opts "$@"
    local here; here=$(local_root)
    mkdir -p "$here/logs/rsl_rl" "$here/logs/slurm"
    local src="$CARC_USER@$CARC_HOST:/scratch1/$CARC_USER/joga/logs"
    maybe rsync -avh "$src/rsl_rl/" "$here/logs/rsl_rl/"
    maybe rsync -avh "$src/slurm/" "$here/logs/slurm/"
}

# =============================================================================
# setup — COMPUTE node, once per uv.lock change
# =============================================================================
mode_setup() {
    echo "=== joga CARC setup: venv=$VENV repo=$JOGA ==="
    [[ -f $JOGA/uv.lock ]] || { echo "[fatal] no $JOGA/uv.lock — run 'push' from your machine first"; exit 1; }
    command -v uv >/dev/null || {
        echo "[setup] installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    }
    # The venv lives outside the synced tree so push --delete can't touch it.
    ( cd "$JOGA" && UV_PROJECT_ENVIRONMENT=$VENV uv sync --frozen --python 3.11 )
    mkdir -p "$WARP_CACHE" "$JOGA/logs/slurm/manifests"
    # Guards a partial wheel install and checks joga's tasks register through
    # mjlab's entry point. MUJOCO_GL=disable: a CPU node has no EGL driver.
    # The first import byte-compiles torch/scipy/mjlab on /scratch1 (network FS):
    # minutes, not a hang. Later imports reuse the .pyc files.
    echo "[setup] import check — first run can take several minutes on /scratch1, don't interrupt"
    local rc=0
    MUJOCO_GL=disable "$VENV/bin/python" -c \
        "import torch; assert torch.Tensor; from mjlab.tasks.registry import load_env_cfg; load_env_cfg('Joga-Dribble'); print('[setup] import torch + Joga-Dribble cfg: OK')" \
        || rc=$?
    if (( rc == 130 )); then echo "[setup] import check interrupted — rerun setup (uv sync is a no-op now)"; exit 1; fi
    (( rc == 0 )) || { echo "[fatal] import check failed (rc=$rc) — see traceback above"; exit 1; }
    echo "=== setup done. Next: python3 workflows/carc/scout.py, then bench / submit ==="
}

# =============================================================================
# sbatch (login node)
# =============================================================================
do_sbatch() {  # do_sbatch <extra sbatch flags...> -- <payload args...>
    local flags=() payload=()
    while [[ $1 != -- ]]; do flags+=("$1"); shift; done; shift
    payload=("$@")
    # Neutral job-name (vibe): keeps experiment identity out of cluster-wide squeue.
    local cmd=(sbatch --job-name=train --partition="$PART"
               --export="ALL,WANDB_PROJECT=$WANDB_PROJECT"
               ${ACCOUNT:+--account=$ACCOUNT}
               --gres="gpu:$GPU:1" --cpus-per-task=$CPUS_PER_GPU --mem=${MEM_GB_PER_GPU}G
               --time="${HOURS}:00:00"
               --output="$JOGA/logs/slurm/%x-%j.out" --error="$JOGA/logs/slurm/%x-%j.err"
               "${flags[@]}" "$SELF" "${payload[@]}")
    if [[ $DRY = 1 ]]; then echo "[dry-run] ${cmd[*]}"; return; fi
    [[ -d $VENV ]] || { echo "[fatal] no venv at $VENV — run setup on a compute node"; exit 1; }
    mkdir -p "$JOGA/logs/slurm"
    "${cmd[@]}"
    squeue --me
}

snapshot_manifest() {  # frozen at submit, so later edits don't change a queued job
    [[ -f $MANIFEST ]] || { echo "[fatal] manifest not found: $MANIFEST"; exit 1; }
    local snap="$JOGA/logs/slurm/manifests/$(date +%Y%m%d_%H%M%S).tsv"
    if [[ $DRY = 1 ]]; then snap=$MANIFEST; else
        mkdir -p "$(dirname "$snap")"; grep -vE '^\s*(#|$)' "$MANIFEST" > "$snap"; fi
    echo "$snap"
}

mode_submit() {
    parse_opts "$@"
    [[ ${#RUN_ARGS[@]} -ge 2 ]] || { usage; exit 2; }
    do_sbatch -- run "$ENVS" "$ITERS" "$LOGGER" "${RUN_ARGS[@]}"
}

mode_sweep() {
    parse_opts "$@"
    [[ -n $MANIFEST ]] || { echo "[fatal] sweep needs --manifest"; exit 2; }
    local snap; snap=$(snapshot_manifest)
    local lines; lines=$(grep -cvE '^\s*(#|$)' "$snap")
    do_sbatch --array="0-$((lines - 1))" \
        --output="$JOGA/logs/slurm/%x-%A_%a.out" --error="$JOGA/logs/slurm/%x-%A_%a.err" \
        -- run-array "$ENVS" "$ITERS" "$LOGGER" "$snap"
}

mode_bench() {
    parse_opts "$@"
    HOURS=1
    do_sbatch -- run-bench ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
}

# =============================================================================
# payloads (inside the allocation)
# =============================================================================
setup_run_env() {
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
    export WARP_CACHE_PATH=$WARP_CACHE MUJOCO_GL=egl PYTHONUNBUFFERED=1
    export WANDB_PROJECT WANDB_DIR="$JOGA/wandb"
    JOB_LOG_DIR=$JOGA/logs/slurm/${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}
    mkdir -p "$JOB_LOG_DIR" "$WARP_CACHE"
    local drv; drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    [[ ${drv%%.*} -ge 525 ]] || { echo "[fatal] driver $drv < 525 (warp floor)"; exit 1; }
    echo "=== $(hostname) | job ${SLURM_JOB_ID:-?} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | driver $drv ==="
    cd "$JOGA"   # mjlab writes logs/rsl_rl/<experiment>/ relative to cwd
}

run_one() {  # run_one <task> <run_name> [ovr...]
    local task=$1 name=$2; shift 2
    echo "=== $name | task=$task | envs=$ENVS iters=$ITERS logger=$LOGGER ${*:+ovr=$*} ==="
    train "$task" \
        --env.scene.num-envs "$ENVS" \
        --agent.max-iterations "$ITERS" \
        --agent.run-name "$name" \
        --agent.logger "$LOGGER" \
        "$@" \
        > "$JOB_LOG_DIR/train.out" 2> "$JOB_LOG_DIR/train.err"
    echo "=== done | $JOB_LOG_DIR/train.{out,err} ==="
}

mode_run() {  # run <envs> <iters> <logger> <task> <run_name> [ovr...]
    ENVS=$1 ITERS=$2 LOGGER=$3; shift 3
    setup_run_env
    run_one "$@"
}

mode_run_array() {  # run-array <envs> <iters> <logger> <snap>
    ENVS=$1 ITERS=$2 LOGGER=$3; local snap=$4
    setup_run_env
    local line; line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$snap")
    [[ -n $line ]] || { echo "[fatal] no manifest line $SLURM_ARRAY_TASK_ID"; exit 1; }
    # shellcheck disable=SC2086
    run_one $line
}

mode_run_bench() {  # run-bench [joga-bench flags...]
    setup_run_env
    joga-bench "$@" | tee "$JOB_LOG_DIR/bench.out"
}

usage() { sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'; }

MODE=${1:-}; [[ $# -gt 0 ]] && shift
case "$MODE" in
    push)      mode_push "$@" ;;
    pull)      mode_pull "$@" ;;
    setup)     mode_setup ;;
    bench)     mode_bench "$@" ;;
    submit)    mode_submit "$@" ;;
    sweep)     mode_sweep "$@" ;;
    run)       mode_run "$@" ;;
    run-array) mode_run_array "$@" ;;
    run-bench) mode_run_bench "$@" ;;
    *)         usage; exit 2 ;;
esac
