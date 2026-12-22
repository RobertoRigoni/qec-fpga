import csv
import datetime
import subprocess

METRICS_PATH = "results/metrics.csv"

# Short hash of HEAD, marked -dirty if tracked files other than the ignored paths have uncommitted changes
def commit_hash(ignore: list) :
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."] + [f":(exclude){p}" for p in ignore],
                           capture_output=True, text=True).stdout.strip()
    if dirty :
        print("warning: uncommitted changes, so the commit hash doesn't match the code that ran")
        commit += "-dirty"

    return commit

# Appends one headline number to results/metrics.csv, tagged with today's date and the current commit
def log_metric(phase: str, code: str, metric: str, value: float, unit: str, command: str, notes: str) :
    # metrics.csv itself doesn't count, or every row after the first one in a run would be marked dirty
    commit = commit_hash(ignore=[METRICS_PATH])

    with open(METRICS_PATH, "a", newline="") as f :
        csv.writer(f).writerow([datetime.date.today().isoformat(), commit, phase, code, metric, value, unit, command, notes])
