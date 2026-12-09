"""Time matched full epochs on the new split before choosing a loader for the study."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
from filelock import FileLock

from prepare_nested_budgets import ROOT, STUDY, package_path
from train_extension_student import save_json


def run_probe(package, name, flags, reference, deadline):
    audit = package / "training" / name / "audit.json"
    if audit.exists():
        raise FileExistsError(audit)
    args = [sys.executable, "-u", str(ROOT/"scripts/train_extension_student.py"), "--study-root", str(package),
            "--run", "1", "--seed", "42", "--name", name, "--probe-epochs", "3", *flags]
    if reference:
        args.extend(["--reference-audit", str(reference)])
    logs = package / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / f"{name}.log").open("w", encoding="utf-8") as out:
        child = subprocess.Popen(args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                 env=os.environ | {"YOLO_OFFLINE":"true", "PYTHONUTF8":"1"})
        try:
            code = child.wait(timeout=max(0,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            children = psutil.Process(child.pid).children(recursive=True)
            child.terminate()
            for worker in children:
                try:
                    worker.terminate()
                except psutil.NoSuchProcess:
                    pass
            child.wait()
            raise
    if code:
        raise RuntimeError(f"Benchmark exited with {code}; see {logs / (name + '.log')}")
    a = json.loads(audit.read_text())
    if len(a["epochs"]) != 3 or a["status"] != "completed":
        raise RuntimeError(f"Incomplete benchmark: {audit}")
    warmed = a["epochs"][1:]
    keys = ["epoch_wall_s","train_s","train_loader_wait_s","validation_s","save_s",
            "between_train_epochs_s","peak_allocated_gib","peak_reserved_gib","min_host_available_gib"]
    stats = {key: statistics.mean(e[key] for e in warmed) for key in keys}
    exact = True
    if reference:
        comparison = a["comparison"]
        exact = (comparison["initial_weights_identical"] and all(comparison["matched_batch_fields"].values())
                 and all(comparison["epoch_weights_identical"]) and comparison["max_abs_batch_loss_delta"] == 0
                 and comparison["max_abs_final_state_delta"] == 0)
    return dict(audit=str(audit), warmed_means=stats, exact_match=exact, training_flags=flags)


def benchmark(args):
    if not 0 < args.minutes:
        raise ValueError("A positive benchmark time allowance is required")
    # GPU time starts with the first launched probe. No background workloads are modified.
    pkg = package_path(42,args.budget)
    common = ["--sgd"]
    if args.shared:
        # Keep both candidates within the same allocation and host-RAM limits. Change only
        # the validation loader; evaluation order and train-time BatchNorm are unaffected.
        common += ["--checkpoint-activations","--vram-gib",str(args.cap_gib),"--logical-workers","8"]
        base, candidate = common + ["--validation-workers","0"], common + ["--validation-workers","1"]
    else:
        base = common + ["--validation-workers","0"]
        candidate = base + ["--logical-workers","8"]
    deadline = time.monotonic() + args.minutes * 60
    reference = None
    recorded = []
    for suffix, flags in (("base-a",base),("candidate",candidate),("base-b",base)):
        name = f"probe-{args.tag}-{suffix}"
        result = run_probe(pkg,name,flags,reference,deadline)
        reference = reference or Path(result["audit"])
        recorded.append(result)
        print(name,result["warmed_means"],result["exact_match"],flush=True)
    first, trial, repeat = recorded
    if not repeat["exact_match"]:
        raise RuntimeError("Baseline repeat differed on at least one batch, loss, update or weight")
    x,y,z = (r["warmed_means"]["epoch_wall_s"] for r in recorded)
    measured = (x+z)/2-y
    noise = abs(x-z)
    chosen = candidate if trial["exact_match"] and measured > noise else base
    report = dict(probes=recorded,measured_candidate_seconds_saved_per_epoch=measured,
                  baseline_repeat_spread_seconds=noise, training_flags=chosen,
                  time_cap_minutes=args.minutes, elapsed_seconds=args.minutes*60-(deadline-time.monotonic()),
                  host_available_gib=psutil.virtual_memory().available/2**30)
    save_json(pkg.parent.parent/"benchmark.json",report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--minutes",type=float,required=True)
    cli.add_argument("--budget", type=int, choices=(20,75), default=20)
    cli.add_argument("--shared",action="store_true")
    cli.add_argument("--cap-gib",type=float,default=4.8)
    cli.add_argument("--tag",default="v1")
    args = cli.parse_args()
    with FileLock(STUDY/".pipeline.lock",timeout=0):
        benchmark(args)
