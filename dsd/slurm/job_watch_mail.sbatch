#!/bin/bash
# Email when any of this user's SLURM jobs fails or finishes, so a failure is noticed even when
# nobody (and no agent session) is watching. Read-only: it only calls sacct/squeue and reads logs.
#
# Submit (from anywhere; SLURM keeps its own copy of this script):
#   sbatch --export=ALL,RECIPIENTS="a@x.edu b@y.edu" slurm/job_watch_mail.sbatch
#
# What it sends:
#   - at start: one email listing the jobs it is watching;
#   - a job ends FAILED / TIMEOUT / CANCELLED / NODE_FAIL / OUT_OF_MEMORY: an email at the next
#     poll, with the last lines of its log;
#   - jobs end COMPLETED: one digest email per poll, with each job's `RESULT ...` log lines;
#   - nothing of ours is queued or running any more: one "queue is empty" email.
# Jobs that had already ended when the watcher started are never mailed.
#
# Environment:
#   RECIPIENTS   space-separated addresses (required)
#   NAME_RE      only watch jobs whose name matches this regex (default: all but the watcher)
#   POLL_SEC     default 300
#   STATE        default <logs>/job_watch_state.json; makes resubmission safe
#   DRY_RUN=1    print the emails instead of sending them, poll once and exit
#   RELAY        SMTP relay, default master.cm.cluster (compute nodes run no local mail service)
#   SENDER       From address, default <user>@login03.cm.cluster
#   SELF         path of this script, for resubmitting itself shortly before the time limit
#   LOGS         directory for the watcher's own log and state
#
# Logs of watched jobs are looked up as <job WorkDir>/slurm/logs/<job name>-<job id>.out, the
# convention of every job script in this repository.
#SBATCH --job-name=job-watch-mail
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=genoa-std
#SBATCH --gres=none
#SBATCH --cpus-per-task=1
#SBATCH --time=5-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/vast/projects/dbgoodma/goodman-laboratory/pbayat/projects/cis6270/projects/2/Draft-State-Diffusion/dsd/slurm/logs/%x-%j.out
#SBATCH --error=/vast/projects/dbgoodma/goodman-laboratory/pbayat/projects/cis6270/projects/2/Draft-State-Diffusion/dsd/slurm/logs/%x-%j.out

set -uo pipefail
DSD=/vast/projects/dbgoodma/goodman-laboratory/pbayat/projects/cis6270/projects/2/Draft-State-Diffusion/dsd
export LOGS="${LOGS:-$DSD/slurm/logs}"
export SELF="${SELF:-$DSD/slurm/job_watch_mail.sbatch}"
export STATE="${STATE:-$LOGS/job_watch_state.json}"
[[ -n "${RECIPIENTS:-}" ]] || { echo "set RECIPIENTS" >&2; exit 2; }

resubmit() {
    echo "$(date '+%F %T') time limit near: resubmitting the watcher"
    kill "${PY_PID}" 2>/dev/null
    wait "${PY_PID}" 2>/dev/null
    sbatch --export=ALL "${SELF}"
    exit 0
}
trap resubmit USR1

python3 -u - <<'PY' &
import datetime as dt
import getpass
import json
import os
import re
import smtplib
import subprocess
import time
from email.message import EmailMessage

RECIPIENTS = os.environ["RECIPIENTS"].split()
NAME_RE = re.compile(os.environ.get("NAME_RE", ".*"))
POLL_SEC = int(os.environ.get("POLL_SEC", "300"))
STATE = os.environ["STATE"]
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
RELAY = os.environ.get("RELAY", "master.cm.cluster")
USER = getpass.getuser()
SENDER = os.environ.get("SENDER", f"{USER}@login03.cm.cluster")
SELF_ID = os.environ.get("SLURM_JOB_ID", "")
BAD = ("FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "PREEMPTED")
LIVE = ("PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED", "COMPLETING", "CONFIGURING")


def now():
    return f"{dt.datetime.now():%F %T}"


def jobs():
    """{job id: dict} for this user's jobs of the last 7 days, without the watcher itself."""
    since = (dt.datetime.now() - dt.timedelta(days=7)).strftime("%Y-%m-%dT%H:%M")
    out = subprocess.run(["sacct", "-u", USER, "-S", since, "-X", "-n", "-P", "-o",
                          "JobID,JobName,State,Elapsed,Partition,ExitCode,WorkDir"],
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[:200])
    res = {}
    for line in out.stdout.splitlines():
        f = line.split("|")
        if len(f) < 7 or f[0] == SELF_ID or f[1] == "job-watch-mail" or not NAME_RE.search(f[1]):
            continue
        res[f[0]] = dict(name=f[1], state=f[2].split()[0], elapsed=f[3], partition=f[4], exit=f[5], workdir=f[6])
    return res


def log_path(jid, j):
    return os.path.join(j["workdir"], "slurm", "logs", f"{j['name']}-{jid}.out")


def log_tail(jid, j, n=15):
    try:
        with open(log_path(jid, j), "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            lines = [l for l in f.read().decode("utf-8", "replace").splitlines() if not l.startswith("wandb:")]
    except OSError as e:
        return f"(log not readable: {e})"
    return "\n".join(l[:300] for l in lines[-n:])


def results(jid, j):
    try:
        with open(log_path(jid, j), "rb") as f:
            txt = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [l[:400] for l in txt.splitlines() if l.startswith("RESULT ")][-8:]


def send(subject, body):
    if DRY_RUN:
        print(f"--- DRY RUN to {RECIPIENTS}\nSubject: {subject}\n\n{body}\n---")
        return True
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, SENDER, ", ".join(RECIPIENTS)
    msg.set_content(body)
    try:
        with smtplib.SMTP(RELAY, 25, timeout=30) as smtp:
            refused = smtp.send_message(msg)
    except (OSError, smtplib.SMTPException) as e:
        print(f"{now()} SEND FAILED (will retry) subject={subject!r}: {e!r}")
        return False
    print(f"{now()} sent subject={subject!r} refused={refused}")
    return True


def load():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)


def describe(jid, j):
    return f"{jid}  {j['name']}  {j['state']}  elapsed {j['elapsed']}  {j['partition']}  exit {j['exit']}"


state = load()
first = state is None
if first:
    state = {"mailed": {}, "empty_mailed": True}

while True:
    try:
        cur = jobs()
    except Exception as e:  # sacct can time out; try again at the next poll
        print(f"{now()} sacct failed: {e!r}")
        if DRY_RUN:
            break
        time.sleep(POLL_SEC)
        continue
    live = {i: j for i, j in cur.items() if j["state"] in LIVE}

    if first:
        # everything already finished is history: never mail it
        for i, j in cur.items():
            if j["state"] not in LIVE:
                state["mailed"][i] = j["state"]
        body = "Watching these jobs (an email follows when one fails or finishes):\n\n" + \
               ("\n".join(describe(i, j) for i, j in sorted(live.items())) or "(none queued or running right now)")
        send(f"[job watch] started, {len(live)} job(s) queued or running", body)
        first = False
        save(state)

    bad, done = [], []
    for i, j in sorted(cur.items()):
        if j["state"] in LIVE or state["mailed"].get(i) == j["state"]:
            continue
        (bad if j["state"] in BAD else done).append(i)

    for i in bad:
        j = cur[i]
        body = describe(i, j) + f"\n\nlog: {log_path(i, j)}\n\nlast lines:\n{log_tail(i, j)}"
        if send(f"[job watch] {j['state']}: {j['name']} ({i})", body):
            state["mailed"][i] = j["state"]
    if done:
        parts = []
        for i in done:
            parts.append(describe(i, cur[i]))
            parts += ["    " + r for r in results(i, cur[i])]
        still = f"\n\nStill queued or running: {len(live)}"
        if send(f"[job watch] {len(done)} job(s) completed", "\n".join(parts) + still):
            for i in done:
                state["mailed"][i] = cur[i]["state"]

    if live:
        state["empty_mailed"] = False
    elif not state.get("empty_mailed"):
        if send("[job watch] queue is empty", "None of your jobs is queued or running any more."):
            state["empty_mailed"] = True
    save(state)
    print(f"{now()} poll: {len(live)} live, {len(bad)} bad, {len(done)} completed")
    if DRY_RUN:
        break
    time.sleep(POLL_SEC)
PY
PY_PID=$!
wait "${PY_PID}"
