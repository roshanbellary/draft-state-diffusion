# shellcheck shell=bash
# Out-dir lock for training jobs. Sourced by slurm_train_common.sh when RUN_LOCK=1.
#
# Purpose: the same run (same out_dir) may be queued on several partitions at
# once, so that whichever starts first does the work. The lock makes sure only
# one job at a time trains in an out_dir:
#
#   <out_dir>/RUN_LOCK   first word = the SLURM job id that holds the directory
#
# A job that finds the lock held by a job SLURM still reports as running leaves
# without touching the directory. A lock whose job is gone (finished, cancelled,
# killed at the hard time limit) is stale and is taken over. The check and the
# write happen under a mkdir mutex, which is atomic on NFS.
#
# Functions:
#   run_lock_acquire <out_dir> <job_id>   0 = this job now holds the lock;
#                                         1 = held by a running job (leave quietly);
#                                         2 = holder's state could not be queried
#       RUN_LOCK_STATUS holds a one-line description either way.
#   run_lock_release <out_dir> <job_id>   removes the lock if this job holds it
#
# Environment: SQUEUE_BIN (default squeue), RUN_LOCK_MUTEX_WAIT seconds before a
# leftover mutex is broken (default 120).

RUN_LOCK_NAME="RUN_LOCK"

# 0 = SLURM reports the job as running; 1 = it is not; 2 = could not find out
_run_lock_holder_alive() {
    local id="$1" out rc try
    [[ "${id}" =~ ^[0-9]+$ ]] || return 1
    for try in 1 2 3; do
        out=$("${SQUEUE_BIN:-squeue}" -h -j "${id}" -o %T 2>&1)
        rc=$?
        if [[ ${rc} -eq 0 ]]; then
            case "${out}" in
                RUNNING|COMPLETING|CONFIGURING|SUSPENDED|STOPPED|RESIZING|SIGNALING|STAGE_OUT) return 0 ;;
                *) return 1 ;;   # empty (left the queue), PENDING, or a terminal state
            esac
        fi
        # a job the controller no longer remembers is reported as an error, not as an empty list
        [[ "${out}" == *"Invalid job id"* ]] && return 1
        sleep "${RUN_LOCK_RETRY_SEC:-5}"
    done
    return 2
}

run_lock_acquire() {
    local dir="$1" me="$2"
    local lock="${dir}/${RUN_LOCK_NAME}" mutex="${dir}/.${RUN_LOCK_NAME}.mutex" waited=0 holder="" alive rc=0
    until mkdir "${mutex}" 2>/dev/null; do
        sleep 2
        waited=$((waited + 2))
        if (( waited >= ${RUN_LOCK_MUTEX_WAIT:-120} )); then
            rmdir "${mutex}" 2>/dev/null   # a job died inside the critical section
            waited=0
        fi
    done
    RUN_LOCK_STATUS="acquired by ${me}"
    if [[ -f "${lock}" ]]; then
        holder=$(awk 'NR == 1 {print $1}' "${lock}")
        if [[ -n "${holder}" && "${holder}" != "${me}" ]]; then
            _run_lock_holder_alive "${holder}"
            alive=$?
            if [[ ${alive} -eq 0 ]]; then
                RUN_LOCK_STATUS="held by running job ${holder}"
                rc=1
            elif [[ ${alive} -eq 2 ]]; then
                RUN_LOCK_STATUS="held by job ${holder}, whose state could not be queried"
                rc=2
            else
                RUN_LOCK_STATUS="acquired by ${me} (stale lock of job ${holder} replaced)"
            fi
        fi
    fi
    if [[ ${rc} -eq 0 ]]; then
        printf '%s %s %s\n' "${me}" "$(hostname)" "$(date -Is)" > "${lock}.tmp.${me}" \
            && mv -f "${lock}.tmp.${me}" "${lock}" \
            || { RUN_LOCK_STATUS="could not write ${lock}"; rc=2; }
    fi
    rmdir "${mutex}" 2>/dev/null
    return ${rc}
}

run_lock_release() {
    local lock="$1/${RUN_LOCK_NAME}"
    if [[ -f "${lock}" && "$(awk 'NR == 1 {print $1}' "${lock}")" == "$2" ]]; then
        rm -f "${lock}"
    fi
    return 0
}
