"""
Training monitor — watches active experiments and auto-recovers from failures.

Watches:
  - DiagGym world model training (task9)
  - Any future experiment logs added to WATCH_LOGS

Failure detection:
  CUDA OOM / NaN loss / Traceback / process death → auto-restart from latest checkpoint

Run in tmux window 'monitor' of session 'diaggym'.
"""
import os, re, time, glob, subprocess, json, signal
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────
TRAINING_LOG   = "/ThetaAI/wenna/survey/diaggym_repro/logs/experiments/task9_diaggym_train.log"
MONITOR_LOG    = "/ThetaAI/wenna/survey/diaggym_repro/logs/experiments/monitor.log"
CKPT_DIR       = "/ThetaAI/wenna/survey/diaggym_repro/models/DiagGym-7B"
TRAIN_SCRIPT   = "/ThetaAI/wenna/survey/code/DiagGym/DiagGym/train/run_diaggym_repro.sh"
TRAIN_LOG_DIR  = "/ThetaAI/wenna/survey/diaggym_repro/logs/experiments"
PYTHON         = "/ThetaAI/wenna/envs/diaggym/bin/python"

CHECK_INTERVAL = 60        # seconds between checks
MAX_RETRIES    = 3         # max auto-restart attempts
STALL_STEPS    = 50        # restart if no new step for this many minutes
# ──────────────────────────────────────────────────────────────────────────────

FAILURE_PATTERNS = [
    (r"CUDA out of memory",               "OOM"),
    (r"OutOfMemoryError",                 "OOM"),
    (r"'loss':\s*nan",                    "NAN_LOSS"),
    (r"'loss':\s*inf",                    "INF_LOSS"),
    (r"grad_norm.*inf",                   "INF_GRAD"),
    (r"Traceback \(most recent call",     "TRACEBACK"),
    (r"RuntimeError",                     "RUNTIME_ERROR"),
    (r"NCCL error",                       "NCCL_ERROR"),
    (r"Killed",                           "KILLED"),
]

SUCCESS_PATTERN = re.compile(r"(\d+)/5175.*epoch.*15")   # final epoch/step

retry_count = 0
last_step = 0
last_step_time = time.time()
_prev_active_log = None


def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(MONITOR_LOG, "a") as f:
        f.write(line + "\n")


def latest_checkpoint() -> str | None:
    ckpts = glob.glob(os.path.join(CKPT_DIR, "checkpoint-*"))
    ckpts = [c for c in ckpts if os.path.isdir(c)]
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: int(x.rsplit("-", 1)[-1]))
    return ckpts[-1]


def current_train_log() -> str:
    logs = glob.glob(os.path.join(TRAIN_LOG_DIR, "task9_diaggym_train*.log"))
    if not logs:
        return TRAINING_LOG
    return max(logs, key=os.path.getmtime)


def training_pids() -> list[int]:
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "run_diaggym_repro.sh|DiagGym.*training.py"],
            text=True
        ).strip()
        return [int(p) for p in out.splitlines() if p]
    except subprocess.CalledProcessError:
        return []


def get_last_step(log_path: str) -> int:
    """Parse the latest step number from training log."""
    try:
        with open(log_path) as f:
            content = f.read()
        steps = re.findall(r"(\d+)/5175", content)
        return int(steps[-1]) if steps else 0
    except Exception:
        return 0


_file_offsets: dict[str, int] = {}   # tracks read position per log file

def scan_new_errors(log_path: str) -> list[str]:
    """Return error types found only in newly written log content since last check."""
    try:
        size = os.path.getsize(log_path)
    except OSError:
        return []

    offset = _file_offsets.get(log_path, size)  # first run: start from current end
    if size <= offset:
        _file_offsets[log_path] = size
        return []

    with open(log_path, "rb") as f:
        f.seek(offset)
        new_content = f.read(size - offset).decode("utf-8", errors="replace")
    _file_offsets[log_path] = size

    found = []
    for pattern, label in FAILURE_PATTERNS:
        if re.search(pattern, new_content):
            found.append(label)
    return list(set(found))


def restart_training(reason: str, oom: bool = False):
    global retry_count, last_step, last_step_time

    if retry_count >= MAX_RETRIES:
        log(f"[MONITOR] Max retries ({MAX_RETRIES}) reached — manual intervention required.")
        return

    ckpt = latest_checkpoint()
    retry_count += 1
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_log = os.path.join(TRAIN_LOG_DIR, f"task9_diaggym_train_retry{retry_count}_{ts}.log")

    # Build restart command
    cmd = f"bash {TRAIN_SCRIPT}"
    if ckpt:
        cmd += f" --resume_from_checkpoint {ckpt}"
    if oom:
        # Halve gradient accumulation for OOM (requires modifying the script temporarily)
        log(f"[MONITOR] OOM detected — consider reducing gradient_accumulation_steps manually.")

    log(f"[MONITOR] Restarting training (retry {retry_count}/{MAX_RETRIES}), reason={reason}, ckpt={ckpt}")
    log(f"[MONITOR] Log → {new_log}")

    # Launch in background, output to new log
    subprocess.Popen(
        ["bash", "-c", f"PYTHONPATH=/ThetaAI/wenna/survey/code/DiagGym:$PYTHONPATH {cmd} 2>&1 | tee {new_log}"],
        cwd="/ThetaAI/wenna/survey/code/DiagGym/DiagGym/train",
        start_new_session=True,
    )

    last_step = 0
    last_step_time = time.time()
    time.sleep(30)  # give it time to boot before next check


def write_status(step: int, pids: list, errors: list):
    status = {
        "timestamp": datetime.now().isoformat(),
        "step": step,
        "total_steps": 5175,
        "pct": round(step / 5175 * 100, 1),
        "training_pids": pids,
        "retry_count": retry_count,
        "last_errors": errors,
    }
    path = os.path.join(TRAIN_LOG_DIR, "monitor_status.json")
    with open(path, "w") as f:
        json.dump(status, f, indent=2)


def main():
    global last_step, last_step_time, retry_count, _prev_active_log

    log(f"[MONITOR] Started. Watching {TRAIN_LOG_DIR}/task9_diaggym_train*.log (active log auto-detected)")
    log(f"[MONITOR] Check interval: {CHECK_INTERVAL}s | Max retries: {MAX_RETRIES}")

    while True:
        try:
            active_log = current_train_log()
            if active_log != _prev_active_log:
                last_step = 0
                last_step_time = time.time()
                _prev_active_log = active_log
            pids = training_pids()
            step = get_last_step(active_log)
            errors = scan_new_errors(active_log)

            # Update stall tracker
            if step > last_step:
                last_step = step
                last_step_time = time.time()

            stall_min = (time.time() - last_step_time) / 60

            # ── Check for success ───────────────────────────────────────────
            if step >= 5170:
                log(f"[MONITOR] Training complete at step {step}. Exiting.")
                write_status(step, pids, [])
                break

            # ── Check for errors ────────────────────────────────────────────
            if errors:
                log(f"[MONITOR] Errors detected: {errors} at step {step}")
                if "OOM" in errors:
                    restart_training("OOM", oom=True)
                elif any(e in errors for e in ["NAN_LOSS", "INF_LOSS", "INF_GRAD"]):
                    restart_training("NAN/INF")
                elif any(e in errors for e in ["TRACEBACK", "RUNTIME_ERROR", "NCCL_ERROR", "KILLED"]):
                    restart_training("CRASH")
                continue

            # ── Check process death ──────────────────────────────────────────
            if not pids and step < 5170:
                log(f"[MONITOR] Training process not found (step={step}, stall={stall_min:.1f}min)")
                if stall_min > 5:
                    restart_training("PROCESS_DEAD")
                continue

            # ── Check stall ──────────────────────────────────────────────────
            if pids and stall_min > STALL_STEPS:
                log(f"[MONITOR] Stall detected: no new step for {stall_min:.0f} min (last step={step})")
                restart_training("STALL")
                continue

            # ── Normal ───────────────────────────────────────────────────────
            write_status(step, pids, [])
            log(f"[MONITOR] OK — step {step}/5175 ({step/5175:.1%}) | pids={pids} | stall={stall_min:.1f}min")

        except Exception as e:
            log(f"[MONITOR] Monitor error (non-fatal): {e}")

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: exit(0))
    signal.signal(signal.SIGINT,  lambda *_: exit(0))
    main()
