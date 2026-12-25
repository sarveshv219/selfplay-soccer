#!/usr/bin/env python3
"""CARC Discovery traffic scout — run on the LOGIN node, stdlib only.

Answers: "which (gpu_type, count) ask starts soonest AND trains fastest?"
  supply  : sinfo   -> idle/total GPUs per type (drained nodes excluded)
  demand  : squeue  -> pending GPU asks per type ahead of us
  start   : sbatch --test-only probe -> slurm's own estimated start time
  verdict : score = FP32_TFLOPS / max(wait_min, 1)  (MJWarp is FP32 CUDA-core bound)

Usage:
  python3 workflows/carc/scout.py            # one shot
  python3 workflows/carc/scout.py --watch 60 # refresh every 60s
  python3 workflows/carc/scout.py -p gpu     # partition (default: gpu)
"""

import argparse
import os
import re
import subprocess
import sys
import time
from datetime import datetime

# MJWarp throughput proxy: FP32 CUDA-core TFLOPS (see logs/mjwarp_cluster_debrief.md).
# A100 is a trap: prestige card, weak FP32, most contended.
FP32_TFLOPS = {"l40s": 91.6, "a40": 37.4, "a100": 19.5, "v100": 14.0, "p100": 9.3}

# (gpu_type, count) asks worth probing. Full-node l40s=3 kept for packed multi-run.
CANDIDATES = [("l40s", 1), ("l40s", 2), ("l40s", 3), ("a40", 1), ("a40", 2), ("a100", 1)]

GRES_RE = re.compile(r"gpu:([a-z0-9_]+):(\d+)")


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[warn] {' '.join(cmd)}: {e}", file=sys.stderr)
        return ""


def gpu_supply(partition: str) -> dict:
    """{gpu_type: {'total': n, 'used': n, 'idle': n, 'down': n}} from sinfo -N."""
    out = sh(["sinfo", "-h", "-N", "-p", partition,
              "--Format=NodeHost:25,StateCompact:12,Gres:40,GresUsed:40"])
    supply: dict[str, dict] = {}
    for line in out.splitlines():
        if len(line) < 78:
            continue
        state = line[25:37].strip()
        gres, used = line[37:77], line[77:]
        for typ, tot in GRES_RE.findall(gres):
            d = supply.setdefault(typ, {"total": 0, "used": 0, "idle": 0, "down": 0})
            tot = int(tot)
            if any(s in state for s in ("down", "drain", "drng", "maint", "inval")):
                d["down"] += tot
                continue
            u = sum(int(n) for t, n in GRES_RE.findall(used) if t == typ)
            d["total"] += tot
            d["used"] += u
            d["idle"] += max(tot - u, 0)
    return supply


def gpu_demand(partition: str) -> dict:
    """{gpu_type: n_gpus_pending} from squeue pending jobs' tres-per-node."""
    out = sh(["squeue", "-h", "-p", partition, "-t", "PD", "--Format=tres-per-node:60"])
    demand: dict[str, int] = {}
    for typ, n in GRES_RE.findall(out):
        demand[typ] = demand.get(typ, 0) + int(n)
    return demand


def detect_account(partition: str) -> str | None:
    """First slurm account of $USER whose assoc accepts this partition's QoS.

    CARC's gpu QoS rejects --test-only probes without an explicit --account
    ('Invalid account or account/partition combination'). Try each assoc account
    until a probe stops failing on the account gate.
    """
    out = sh(["sacctmgr", "-nP", "show", "assoc", f"user={os.environ.get('USER', '')}",
              "format=account"])
    for acct in dict.fromkeys(a.strip() for a in out.splitlines() if a.strip()):
        p = subprocess.run(
            ["sbatch", "--test-only", "-p", partition, f"--account={acct}",
             "--gres=gpu:1", "--time=1:00:00", "-o", "/dev/null", "--wrap", "true"],
            capture_output=True, text=True, timeout=60)
        if "Invalid account" not in p.stderr + p.stdout:
            return acct
    return None


def probe_start(partition: str, gpu: str, count: int, hours: int = 24,
                account: str | None = None) -> tuple:
    """sbatch --test-only: never enqueues, returns (est_start_datetime|None, raw_msg)."""
    cmd = ["sbatch", "--test-only", "-p", partition, f"--gres=gpu:{gpu}:{count}",
           f"--cpus-per-task={8 * count}", f"--mem={40 * count}G", f"--time={hours}:00:00",
           "-o", "/dev/null", "--wrap", "true"]
    if account:
        cmd.append(f"--account={account}")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    msg = (p.stderr + p.stdout).strip()
    m = re.search(r"to start at (\S+)", msg)
    if not m:
        return None, msg.splitlines()[-1] if msg else "no response"
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"), msg
    except ValueError:
        return None, msg


def partition_policy(partition: str) -> str:
    out = sh(["scontrol", "show", "partition", partition])
    m = re.search(r"OverSubscribe=(\S+)", out)
    return m.group(1) if m else "?"


def fmt_wait(minutes: float) -> str:
    if minutes < 1:
        return "now"
    if minutes < 60:
        return f"{minutes:.0f}m"
    return f"{minutes / 60:.1f}h"


def report(partition: str, hours: int, account: str | None) -> None:
    now = datetime.now()
    supply, demand = gpu_supply(partition), gpu_demand(partition)
    print(f"\n=== CARC scout | {now:%Y-%m-%d %H:%M} | partition={partition} "
          f"(OverSubscribe={partition_policy(partition)}, account={account or '?'}) ===\n")

    print(f"{'gpu':>6} {'idle':>5} {'used':>5} {'total':>6} {'down':>5} {'pending':>8}")
    for typ in sorted(supply, key=lambda t: -FP32_TFLOPS.get(t, 0)):
        s = supply[typ]
        print(f"{typ:>6} {s['idle']:>5} {s['used']:>5} {s['total']:>6} "
              f"{s['down']:>5} {demand.get(typ, 0):>8}")

    rows = []
    for gpu, n in CANDIDATES:
        if gpu not in supply:
            continue
        est, msg = probe_start(partition, gpu, n, hours, account)
        if est:
            wait_min, src = max((est - now).total_seconds() / 60, 0), "slurm"
        elif supply[gpu]["idle"] >= n:
            # No estimate but enough GPUs idle right now -> assume near-immediate.
            wait_min, src = 1.0, "idle"
        else:
            # No estimate, no idle supply: penalize by queue pressure per idle-able GPU.
            up = max(supply[gpu]["total"], 1)
            wait_min = 60.0 * (n + demand.get(gpu, 0)) / up
            src = "queue"
        tf = FP32_TFLOPS.get(gpu, 0)
        score = (tf * n) / max(wait_min, 1)
        rows.append((score, gpu, n, wait_min, tf, src, msg))
    rows.sort(key=lambda r: r[0], reverse=True)

    print(f"\n{'rank':>4} {'ask':>10} {'est_wait':>9} {'basis':>6} {'fp32_TF':>8} {'score':>8}")
    for i, (score, gpu, n, wait, tf, src, _) in enumerate(rows, 1):
        print(f"{i:>4} {gpu + ':' + str(n):>10} {fmt_wait(wait):>9} {src:>6} "
              f"{tf * n:>8.1f} {score:>8.1f}")

    no_est = [r for r in rows if r[5] != "slurm"]
    if no_est:
        print(f"\n[probe] slurm gave no start estimate for {len(no_est)}/{len(rows)} asks; "
              f"sample response:\n        {no_est[0][6]}")

    if rows:
        _, gpu, n, *_ = rows[0]
        mode = "--manifest runs.tsv" if n > 1 else "-- <TASK> <EXP>"
        acct = f" -A {account}" if account else ""
        print(f"\n>>> best ask: gpu:{gpu}:{n}")
        print(f"    bash workflows/carc/train.sh submit -g {gpu} -n {n} -t {hours}{acct} {mode}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--partition", default="gpu")
    ap.add_argument("-t", "--hours", type=int, default=24, help="walltime used in probes")
    ap.add_argument("--watch", type=int, metavar="SEC", help="refresh every SEC seconds")
    ap.add_argument("-A", "--account", help="slurm account (default: auto-detect)")
    args = ap.parse_args()

    account = args.account or detect_account(args.partition)
    if not account:
        print("[warn] no working slurm account found; probes will lack estimates",
              file=sys.stderr)
    while True:
        report(args.partition, args.hours, account)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
