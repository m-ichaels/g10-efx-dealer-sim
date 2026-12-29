"""Run the first family's registered jobs in order, one at a time (the ticks must be converted first). Resumable: a job
whose runs.parquet exists is skipped (its per-day files are cached too). Log: results/full/queue.log."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"
PY = sys.executable
P1 = ("2026-04-01", "2026-06-30")
P2 = ("2026-07-01", "2026-10-23")
CACHE1 = str(FULL / "apr-jun" / "cache")
CACHE2 = str(FULL / "jul-oct" / "cache")

JOBS = [("apr-jun", ["run", *P1, str(FULL / "apr-jun")]),
        ("c5-reputation", ["c5", *P1, str(FULL / "c5-reputation"), "--stats-cache", CACHE1]),
        ("c6-impact", ["c6", *P1, str(FULL / "c6-impact"), "--stats-cache", CACHE1]),
        ("c7-clients", ["c7", *P1, str(FULL / "c7-clients"), "--stats-cache", CACHE1])]
for v in ("capacity:0.5", "capacity:2", "capacity:4", "informed:0.5", "informed:1.5", "hit:0.5", "hit:1.5",
          "spread:0.5", "spread:1.5", "placebo"):
    name = "robust-" + v.replace(":", "-")
    JOBS.append((name, ["run", *P1, str(FULL / name), "--stats-cache", CACHE1, "--variant", v]))
JOBS += [("jul-oct", ["run", *P2, str(FULL / "jul-oct")]),
         ("jul-oct-c6", ["c6", *P2, str(FULL / "jul-oct-c6"), "--stats-cache", CACHE2]),
         ("jul-oct-c7", ["c7", *P2, str(FULL / "jul-oct-c7"), "--stats-cache", CACHE2])]


def log(msg):
    with open(FULL / "queue.log", "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def main():
    FULL.mkdir(parents=True, exist_ok=True)
    for name, args in JOBS:
        out = FULL / name
        if (out / "runs.parquet").exists():
            log(f"{name}: already done")
            continue
        t0 = time.time()
        with open(FULL / f"{name}.log", "w") as f:
            r = subprocess.run([PY, "-m", "g10desk.harness", *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            if r.returncode == 0:
                subprocess.run([PY, "-m", "g10desk.analysis", str(out)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        log(f"{name}: exit {r.returncode} in {time.time() - t0:.0f} s")
    with open(FULL / "reproduce_2112.log", "w") as f:
        subprocess.run([PY, "scripts/reproduce_2112_02269.py"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    log("reproduction of arXiv:2112.02269 done")
    folders = [str(FULL / n) for n in ("apr-jun", "c5-reputation", "c6-impact", "c7-clients")]
    with open(FULL / "holm.log", "w") as f:
        subprocess.run([PY, "-m", "g10desk.analysis", "combine", str(FULL / "holm.json"), *folders], cwd=ROOT,
                       stdout=f, stderr=subprocess.STDOUT)
    log("all done")


if __name__ == "__main__":
    main()
