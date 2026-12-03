# shellcheck shell=bash
# Shared launch logic for the training job scripts. Sourced (not executed) by
#   text8/slurm/train_evaluator.sbatch, dsd/slurm/train_mdlm.sbatch and dsd/slurm/train_draft_lm1b.sbatch
# which set, before sourcing:
#   RUN_LABEL       short name used in messages
#   PY_MODULE       python module to run with -m
#   DEFAULT_CONFIG  config path relative to the project directory
#   DEFAULT_PYTHON  interpreter path relative to the project directory
#   SELF_SBATCH     path of the job script relative to the project directory
#   DEFAULT_MIN_FREE_GB  free space required in the output filesystem at start
#
# Environment variables read here (all optional; pass with sbatch --export=ALL,K=V):
#   CONFIG        training YAML (default: DEFAULT_CONFIG)
#   SEED          seed override; defaults to SLURM_ARRAY_TASK_ID inside a job
#                 array, otherwise to the seed in the config
#   OUT_DIR       checkpoint directory; default is the config's out_dir, with
#                 "_seed<SEED>" appended when a seed override is in effect
#   MAX_STEPS     --max-steps override (keep it identical across segments)
#   STOP_AT       --stop-at passthrough
#   EXTRA_ARGS    extra words appended to the training command
#   CHAIN         1 = resubmit this script when a segment ends at the time
#                 limit with progress made (default 0)
#   MAX_SEGMENTS  upper bound on chained segments (default 6)
#   SEGMENT       index of this segment (set automatically when chaining)
#   ALLOW_CPU     1 = skip the CUDA guard (login-node dry runs only)
#   FRESH         1 = allow starting from scratch in a directory that has a
#                 best.pt but no last.pt
#   MIN_FREE_GB   override DEFAULT_MIN_FREE_GB (0 disables the check)
#   PYTHON        interpreter (default: DEFAULT_PYTHON)
#   POLL_SEC      wind-down polling interval in seconds (default 10)
#   WINDDOWN_MARGIN_SEC    stop this long before the time limit at the latest (default 90)
#   WINDDOWN_FALLBACK_SEC  wind-down length when the job end time is unknown (default 240)
#   SBATCH_BIN    sbatch executable used for chaining (default: sbatch)
#   RUN_LOCK      1 = hold <out_dir>/RUN_LOCK while training, so the same run can
#                 be queued on several partitions and only one job trains at a
#                 time (see slurm_run_lock.sh). A job that finds the directory
#                 held by a running job exits 0 without touching it; when a run
#                 completes, pending jobs of this user with the same job name
#                 are cancelled. Default 0; job scripts may set their own default.
#   WANDB_PROJECT Weights & Biases project. Defaults to "draft-state-diffusion"
#                 once this user has run `wandb login` (or set WANDB_API_KEY);
#                 unset and not logged in = no tracking. WANDB_MODE=disabled
#                 turns tracking off, WANDB_MODE=offline logs to <out_dir>/wandb
#                 only. See dsd/dsd/tracking.py.
#
# Exit codes: 0 run complete, or segment ended cleanly with a current last.pt;
#   2 launch/usage error; 3 CUDA unavailable; 4 not enough disk; 75 a segment
#   reached the time limit without writing any checkpoint; 143 terminated from
#   outside (scancel or hard time limit); otherwise the trainer's exit code.

set -uo pipefail

log() { echo "[launch $(date +%H:%M:%S)] $*"; }
die() { echo "[launch] ERROR: $1" >&2; exit "${2:-2}"; }
mtime_of() { stat -c '%y' "$1" 2>/dev/null || echo none; }

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${PROJECT_DIR}" || die "cannot cd to ${PROJECT_DIR}"
[[ -f "${SELF_SBATCH}" ]] || die "submit from the directory that contains ${SELF_SBATCH} (got ${PROJECT_DIR})"

CONFIG="${CONFIG:-${DEFAULT_CONFIG}}"
PYTHON="${PYTHON:-${DEFAULT_PYTHON}}"
CHAIN="${CHAIN:-0}"
MAX_SEGMENTS="${MAX_SEGMENTS:-6}"
SEGMENT="${SEGMENT:-1}"
ALLOW_CPU="${ALLOW_CPU:-0}"
FRESH="${FRESH:-0}"
MIN_FREE_GB="${MIN_FREE_GB:-${DEFAULT_MIN_FREE_GB:-0}}"
POLL_SEC="${POLL_SEC:-10}"
WINDDOWN_MARGIN_SEC="${WINDDOWN_MARGIN_SEC:-90}"
WINDDOWN_FALLBACK_SEC="${WINDDOWN_FALLBACK_SEC:-240}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
RUN_LOCK="${RUN_LOCK:-0}"
LOCK_ID="${SLURM_JOB_ID:-nojob-$$}"
LOCK_HELD=0
if [[ "${RUN_LOCK}" == 1 ]]; then
    # shellcheck source=slurm_run_lock.sh
    source "$(dirname "${BASH_SOURCE[0]}")/slurm_run_lock.sh" || die "cannot load slurm_run_lock.sh"
fi
SEED_OVERRIDE="${SEED:-${SLURM_ARRAY_TASK_ID:-}}"
JOB_START_EPOCH=$(date +%s)

[[ -f "${CONFIG}" ]] || die "config not found: ${CONFIG}"
[[ -x "${PYTHON}" ]] || die "python interpreter not found: ${PYTHON}"
export PYTHONUNBUFFERED=1
if [[ -z "${WANDB_PROJECT:-}" && "${WANDB_MODE:-}" != disabled ]] \
    && WANDB_SILENT=true "${PYTHON}" -m dsd.tracking > /dev/null 2>&1; then
    export WANDB_PROJECT="draft-state-diffusion"
    # the team that owns the project; override WANDB_ENTITY to log elsewhere
    export WANDB_ENTITY="${WANDB_ENTITY:-pedbb-university-of-pennsylvania}"
fi

# ---------------------------------------------------------------- job header
echo "================ ${RUN_LABEL}: segment ${SEGMENT}/${MAX_SEGMENTS} ================"
echo "date:        $(date -Is)"
echo "node:        $(hostname)"
echo "job:         id=${SLURM_JOB_ID:-none} name=${SLURM_JOB_NAME:-none}" \
     "array=${SLURM_ARRAY_JOB_ID:-none}/${SLURM_ARRAY_TASK_ID:-none}"
echo "allocation:  partition=${SLURM_JOB_PARTITION:-none} qos=${SLURM_JOB_QOS:-none}" \
     "account=${SLURM_JOB_ACCOUNT:-none} cpus=${SLURM_CPUS_ON_NODE:-?} gpus=${SLURM_JOB_GPUS:-?}"
echo "project dir: ${PROJECT_DIR}"
echo "wandb:       project=${WANDB_PROJECT:-none (tracking off)} entity=${WANDB_ENTITY:-default} mode=${WANDB_MODE:-online}"
echo "git commit:  $(git rev-parse HEAD 2>/dev/null || echo unknown)" \
     "(branch $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)," \
     "$(git status --porcelain 2>/dev/null | wc -l) uncommitted paths in the repo)"

TIME_LIMIT=""
END_EPOCH=""
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    TIME_LIMIT=$(squeue -h -j "${SLURM_JOB_ID}" -o %l 2>/dev/null | head -1)
    end_iso=$(squeue -h -j "${SLURM_JOB_ID}" -o %e 2>/dev/null | head -1)
    if [[ "${end_iso}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T ]]; then
        END_EPOCH=$(date -d "${end_iso}" +%s 2>/dev/null || true)
    fi
    echo "time limit:  ${TIME_LIMIT:-unknown} (ends ${end_iso:-unknown})"
fi
echo "---------------- nvidia-smi"
if command -v nvidia-smi > /dev/null; then nvidia-smi 2>&1; else echo "(nvidia-smi not available on this host)"; fi

# ------------------------------------------- CUDA guard and config resolution
RESOLVED_FILE=$(mktemp)
on_exit() {
    rm -f "${RESOLVED_FILE}"
    [[ ${LOCK_HELD} -eq 1 ]] && run_lock_release "${OUT_DIR}" "${LOCK_ID}"
    return 0
}
trap on_exit EXIT
echo "---------------- python / torch"
ALLOW_CPU="${ALLOW_CPU}" "${PYTHON}" - "${CONFIG}" "${RESOLVED_FILE}" <<'PY'
import os, sys
import torch, yaml

cfg_path, out_path = sys.argv[1], sys.argv[2]
print(f"python {sys.version.split()[0]}  torch {torch.__version__}  "
      f"cuda build {torch.version.cuda}  cuda available {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"gpu: {p.name}, {p.total_memory / 2**30:.1f} GiB, capability {torch.cuda.get_device_capability(0)}")
    x = torch.randn(256, 256, device="cuda")
    assert torch.isfinite((x @ x).sum()).item(), "CUDA matmul returned a non-finite value"
elif os.environ.get("ALLOW_CPU") == "1":
    print("WARNING: CUDA unavailable; continuing on CPU because ALLOW_CPU=1 (dry runs only)")
else:
    print("ERROR: torch.cuda.is_available() is False in this environment on this node; refusing "
          "to train on CPU. Fix the PyTorch build / GPU allocation, or set ALLOW_CPU=1 for a "
          "CPU dry run.", file=sys.stderr)
    sys.exit(3)
with open(cfg_path) as f:
    raw = yaml.safe_load(f) or {}
with open(out_path, "w") as f:
    for key in ("out_dir", "seed", "max_steps", "eval_every", "save_every", "batch_size"):
        f.write(f"{key}={raw.get(key, '')}\n")
PY
rc=$?
[[ ${rc} -eq 0 ]] || exit ${rc}

declare -A CFG=()
while IFS='=' read -r key value; do CFG["${key}"]="${value}"; done < "${RESOLVED_FILE}"
[[ -n "${CFG[out_dir]}" && -n "${CFG[seed]}" && -n "${CFG[max_steps]}" ]] \
    || die "${CONFIG} must set out_dir, seed and max_steps explicitly"

SEED_RESOLVED="${SEED_OVERRIDE:-${CFG[seed]}}"
if [[ -z "${OUT_DIR:-}" ]]; then
    OUT_DIR="${CFG[out_dir]}"
    [[ -n "${SEED_OVERRIDE}" ]] && OUT_DIR="${OUT_DIR}_seed${SEED_OVERRIDE}"
fi
[[ "${OUT_DIR}" = /* ]] || OUT_DIR="${PROJECT_DIR}/${OUT_DIR}"
MAX_STEPS_RESOLVED="${MAX_STEPS:-${CFG[max_steps]}}"
# the trainers write last.pt every save_every steps if set, else at every evaluation
SAVE_INTERVAL="${CFG[save_every]}"
[[ -z "${SAVE_INTERVAL}" || "${SAVE_INTERVAL}" == 0 ]] && SAVE_INTERVAL="${CFG[eval_every]}"

echo "---------------- config ${CONFIG}"
cat "${CONFIG}"
echo "---------------- resolved"
echo "seed:        ${SEED_RESOLVED} (config ${CFG[seed]}, override '${SEED_OVERRIDE}')"
echo "out_dir:     ${OUT_DIR}"
echo "max_steps:   ${MAX_STEPS_RESOLVED} (config ${CFG[max_steps]}, override '${MAX_STEPS:-}')"
echo "stop_at:     ${STOP_AT:-none}"
echo "batch_size:  ${CFG[batch_size]} (config only; there is no command-line override)"
echo "last.pt cadence: every ${SAVE_INTERVAL:-?} steps"
echo "chain:       CHAIN=${CHAIN} SEGMENT=${SEGMENT} MAX_SEGMENTS=${MAX_SEGMENTS}"
echo "run lock:    RUN_LOCK=${RUN_LOCK}"

LAST_PT="${OUT_DIR}/last.pt"
BEST_PT="${OUT_DIR}/best.pt"
REPORT="${OUT_DIR}/report.json"
DONE_MARK="${OUT_DIR}/DONE"

if [[ -f "${DONE_MARK}" ]] && grep -qx "max_steps=${MAX_STEPS_RESOLVED}" "${DONE_MARK}"; then
    log "${DONE_MARK} says this run already finished max_steps=${MAX_STEPS_RESOLVED}; nothing to do."
    log "Remove the DONE file to re-run the final evaluation."
    exit 0
fi
if [[ -f "${LAST_PT}" ]]; then
    log "found ${LAST_PT} ($(mtime_of "${LAST_PT}")): resuming"
elif [[ -f "${BEST_PT}" && "${FRESH}" != 1 ]]; then
    die "${OUT_DIR} has best.pt but no last.pt; a fresh start would overwrite best.pt. Choose another OUT_DIR or set FRESH=1."
else
    log "no ${LAST_PT}: starting from step 0"
fi

mkdir -p "${OUT_DIR}" || die "cannot create ${OUT_DIR}"
if [[ "${RUN_LOCK}" == 1 ]]; then
    run_lock_acquire "${OUT_DIR}" "${LOCK_ID}"
    lock_rc=$?
    log "run lock ${OUT_DIR}/RUN_LOCK: ${RUN_LOCK_STATUS}"
    if [[ ${lock_rc} -eq 1 ]]; then
        log "another job is training in this directory; nothing to do."
        exit 0
    elif [[ ${lock_rc} -ne 0 ]]; then
        die "could not establish the run lock; not training in ${OUT_DIR}" 2
    fi
    LOCK_HELD=1
fi
if [[ "${MIN_FREE_GB}" != 0 ]]; then
    free_gb=$(df -PBG "${OUT_DIR}" | awk 'NR==2 {gsub("G", "", $4); print $4}')
    echo "disk:        ${free_gb} GB free in the filesystem of out_dir (need ${MIN_FREE_GB}; quotas are not visible here)"
    (( free_gb >= MIN_FREE_GB )) || die "only ${free_gb} GB free for ${OUT_DIR}, need ${MIN_FREE_GB} GB (MIN_FREE_GB)" 4
fi

# --------------------------------------------------------------------- train
CMD=("${PYTHON}" -u -m "${PY_MODULE}" --config "${CONFIG}" --resume
     --seed "${SEED_RESOLVED}" --out-dir "${OUT_DIR}")
[[ -n "${MAX_STEPS:-}" ]] && CMD+=(--max-steps "${MAX_STEPS}")
[[ -n "${STOP_AT:-}" ]] && CMD+=(--stop-at "${STOP_AT}")
# shellcheck disable=SC2206
[[ -n "${EXTRA_ARGS:-}" ]] && CMD+=(${EXTRA_ARGS})
echo "command:     ${CMD[*]}"
echo "================================================================"

LAST_AT_START=$(mtime_of "${LAST_PT}")
REPORT_AT_START=$(mtime_of "${REPORT}")
WINDDOWN=0
WIND_BASE=""
WIND_DEADLINE=0
STOP_REASON=""
TERM_RECEIVED=0
PY_PID=""

# SIGUSR1 arrives from Slurm (#SBATCH --signal=B:USR1@<lead>) ahead of the time
# limit. The trainers have no signal handling, so the wind-down waits for the
# next periodic last.pt (written atomically) and stops the trainer right after
# it; nothing since that checkpoint is lost.
on_usr1() {
    [[ ${WINDDOWN} -eq 1 ]] && return
    WINDDOWN=1
    WIND_BASE=$(mtime_of "${LAST_PT}")
    local now
    now=$(date +%s)
    if [[ -n "${END_EPOCH}" ]]; then
        WIND_DEADLINE=$((END_EPOCH - WINDDOWN_MARGIN_SEC))
    else
        WIND_DEADLINE=$((now + WINDDOWN_FALLBACK_SEC))
    fi
    log "SIGUSR1: time limit approaching; stopping after the next last.pt refresh," \
        "or in $((WIND_DEADLINE - now)) s at the latest"
}
on_term() {
    TERM_RECEIVED=1
    log "SIGTERM received; forwarding to the trainer"
    [[ -n "${PY_PID}" ]] && kill -TERM "${PY_PID}" 2>/dev/null
}
trap on_usr1 USR1
trap on_term TERM INT

"${CMD[@]}" < /dev/null &
PY_PID=$!

while kill -0 "${PY_PID}" 2>/dev/null; do
    if [[ ${WINDDOWN} -eq 1 && -z "${STOP_REASON}" ]]; then
        if [[ "$(mtime_of "${LAST_PT}")" != "${WIND_BASE}" ]]; then
            STOP_REASON="checkpoint"
            log "last.pt refreshed; stopping the trainer"
            kill -TERM "${PY_PID}" 2>/dev/null
        elif (( $(date +%s) >= WIND_DEADLINE )); then
            STOP_REASON="deadline"
            log "no last.pt refresh before the wind-down deadline; stopping the trainer"
            kill -TERM "${PY_PID}" 2>/dev/null
        fi
    fi
    [[ -n "${STOP_REASON}" || ${TERM_RECEIVED} -eq 1 ]] && break
    sleep "${POLL_SEC}" &
    wait $! 2>/dev/null
done
RC=0
while :; do
    wait "${PY_PID}"
    RC=$?
    kill -0 "${PY_PID}" 2>/dev/null || break
done
trap - USR1

ELAPSED=$(( $(date +%s) - JOB_START_EPOCH ))
LAST_NOW=$(mtime_of "${LAST_PT}")
REPORT_NOW=$(mtime_of "${REPORT}")
echo "================================================================"
log "trainer exit code ${RC} after ${ELAPSED} s (stop reason: ${STOP_REASON:-none})"

if [[ ${RC} -eq 0 && "${REPORT_NOW}" != none && "${REPORT_NOW}" != "${REPORT_AT_START}" ]]; then
    echo "max_steps=${MAX_STEPS_RESOLVED}" > "${DONE_MARK}"
    log "RUN COMPLETE: ${REPORT} written; marked ${DONE_MARK}"
    if [[ "${RUN_LOCK}" == 1 && -n "${SLURM_JOB_NAME:-}" ]]; then
        log "cancelling pending duplicates of this run (job name ${SLURM_JOB_NAME})"
        "${SCANCEL_BIN:-scancel}" --user="${USER}" --name="${SLURM_JOB_NAME}" --state=PENDING 2>/dev/null || true
    fi
    exit 0
fi
if [[ ${RC} -eq 0 ]]; then
    log "trainer stopped before max_steps (STOP_AT=${STOP_AT:-none}); last.pt is current. Not chaining."
    exit 0
fi
if [[ -n "${STOP_REASON}" && ${TERM_RECEIVED} -eq 0 && ${RC} -eq 143 ]]; then
    if [[ "${LAST_NOW}" == "${LAST_AT_START}" ]]; then
        log "FAILED: this segment reached its time limit without writing last.pt even once." \
            "The time limit is shorter than one checkpoint interval (${SAVE_INTERVAL:-?} steps); not chaining."
        exit 75
    fi
    log "SEGMENT ENDED at the time limit; last.pt ($(mtime_of "${LAST_PT}")) holds the progress."
    if [[ "${STOP_REASON}" == deadline ]]; then
        log "WARNING: steps since that last.pt were lost; raise the --signal lead above one checkpoint interval."
    fi
    if [[ "${CHAIN}" != 1 ]]; then
        log "CHAIN is off: resubmit the same command to continue."
    elif (( SEGMENT >= MAX_SEGMENTS )); then
        log "CHAIN stops here: segment ${SEGMENT} reached MAX_SEGMENTS=${MAX_SEGMENTS}. Resubmit by hand to continue."
    else
        SUBMIT=("${SBATCH_BIN}" --parsable)
        [[ -n "${SLURM_JOB_NAME:-}" ]] && SUBMIT+=(--job-name "${SLURM_JOB_NAME}")
        [[ -n "${SLURM_JOB_PARTITION:-}" ]] && SUBMIT+=(--partition "${SLURM_JOB_PARTITION}")
        [[ -n "${SLURM_JOB_QOS:-}" ]] && SUBMIT+=(--qos "${SLURM_JOB_QOS}")
        [[ -n "${SLURM_JOB_ACCOUNT:-}" ]] && SUBMIT+=(--account "${SLURM_JOB_ACCOUNT}")
        [[ -n "${TIME_LIMIT}" ]] && SUBMIT+=(--time "${TIME_LIMIT}")
        SUBMIT+=(--export=ALL "${SELF_SBATCH}")
        export CONFIG OUT_DIR CHAIN MAX_SEGMENTS
        export SEED="${SEED_RESOLVED}" MAX_STEPS="${MAX_STEPS_RESOLVED}" SEGMENT=$((SEGMENT + 1))
        # the next segment may start before this job has exited, so give up the directory first
        if [[ ${LOCK_HELD} -eq 1 ]]; then run_lock_release "${OUT_DIR}" "${LOCK_ID}"; LOCK_HELD=0; fi
        log "CHAIN: submitting segment ${SEGMENT}/${MAX_SEGMENTS}: ${SUBMIT[*]}"
        if next=$("${SUBMIT[@]}"); then
            log "CHAIN: submitted job ${next}"
        else
            log "CHAIN: sbatch failed; resubmit by hand. last.pt is intact."
            exit 2
        fi
    fi
    exit 0
fi
if [[ ${TERM_RECEIVED} -eq 1 ]]; then
    log "TERMINATED from outside (scancel or hard time limit). last.pt, if present, is the last periodic checkpoint. Not chaining."
    exit 143
fi
log "FAILED: trainer exited with code ${RC}. Not chaining."
exit "${RC}"
