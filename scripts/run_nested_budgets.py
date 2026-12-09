"""Train and compare matched segmenters in the nested strawberry label-budget study."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from filelock import FileLock

from prepare_nested_budgets import DATA, ROOT, SEEDS, STUDY, package_path
from stage_extension import check_pseudo_label, index_files, labeled_images, process_dataset
from summarize_extension import write_rows
from train_extension_student import save_json


def execute(script, args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", YOLO_OFFLINE="true")
    with log.open("a", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)],
                       cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)


def train(package, seed, role, flags):
    number = 1 if role == "manual" else 2
    for attempt in range(1, 100):
        name = f"{role}-{attempt}"
        out = package / "training" / name
        audit_path = out / "audit.json"
        if not out.exists():
            execute("train_extension_student.py", ["--run", number, "--study-root", package, "--seed", seed,
                    "--name", name, *(["--teacher"] if role == "teacher" else []), *flags],
                    package / "logs" / f"{name}.log")
        if audit_path.exists() and json.loads(audit_path.read_text())["status"] == "completed":
            audit = json.loads(audit_path.read_text())
            recipe = audit["train_args"]
            if (audit["optimizer"] != "SGD" or recipe["optimizer"] != "SGD" or recipe["momentum"] != 0.9
                    or recipe["lr0"] != 0.01 or recipe["seed"] != seed):
                raise ValueError(f"Completed run has a different SGD recipe: {audit_path}")
            if not (out / "weights/best.pt").is_file():
                raise FileNotFoundError(out / "weights/best.pt")
            return out
    raise RuntimeError(f"Could not finish {package}/{role}")


def generate(package, teacher):
    pool = package / "unlabeled/images"
    boxes, masks = package / "pseudo/boxes", package / "pseudo/masks"
    for kind, folder, args in (("boxes", boxes, ["--conf", 0.25, "--iou", 0.7, "--weights", teacher / "weights/best.pt"]),
                               ("masks", masks, ["--boxes", boxes, "--weights", DATA / "weights/sam2_l.pt"])):
        # The underlying tool verifies all previously completed outputs before reusing them.
        execute("pseudo_label_sam.py", [kind, "--images", pool, "--out", folder, *args],
                package / "logs" / f"{kind}.log")
    human = package / "datasets/run1"
    target = package / "datasets/run2"
    manual = labeled_images(index_files(human / "train/images", ".jpg"), human / "train/labels")
    val = labeled_images(index_files(human / "val/images", ".jpg"), human / "val/labels")
    automatic = labeled_images(index_files(pool, ".jpg"), masks / "labels")
    for _, lab in automatic:
        check_pseudo_label(lab)
    names = [im.name for im, _ in manual + automatic + val]
    if len(names) != 1358 or len(set(names)) != len(names):
        raise ValueError("Pseudo student must cover each original crop exactly once")
    splits = dict(train=sorted(manual + automatic, key=lambda v: v[0].name), val=val)
    if target.exists():
        process_dataset(target, target, splits, create=False)
    else:
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".pseudo-") as tmp:
            stage = Path(tmp) / "dataset"
            process_dataset(stage, target, splits, create=True)
            stage.rename(target)


def evaluate(package, seed, role, out, *, per_iou=False):
    import numpy as np
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader, build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from validate_platforms import PlatformValidator
    from validate_run1_pair import validation_recipe
    path = out / ("common_validation_per_iou.json" if per_iou else "common_validation.json")
    if path.exists():
        return json.loads(path.read_text())
    data_yaml = package_path(SEEDS[0], 20) / "datasets/run1/data.yaml"
    with (STUDY / "memberships.csv").open(newline="") as f:
        mapping = {r["image"]: r["platform"] for r in csv.DictReader(f)
                   if r["seed"] == str(SEEDS[0]) and r["budget"] == "20" and r["role"] == "validation"}
    args, batch = validation_recipe(out / "args.yaml", data_yaml)
    cfg = get_cfg(overrides=args)
    data = check_det_dataset(str(data_yaml), autodownload=False)
    ds = build_yolo_dataset(cfg, data["val"], batch, data, mode="val", rect=True, stride=32)
    loader = build_dataloader(ds, batch=batch, workers=0, shuffle=False, rank=-1, drop_last=False)
    validator = PlatformValidator(mapping, dataloader=loader, args=cfg, save_dir=out / "common_validation")
    metrics = validator(model=out / "weights/best.pt")
    if len(mapping) != 272 or set(validator.image_names) != mapping.keys() or not validator.args.half:
        raise ValueError("Incomplete or incompatible common validation")
    training = json.loads((out / "audit.json").read_text())
    result = dict(seed=seed, budget=int(package.name.removeprefix("budget")), method=role,
                  optimizer_setting=training["train_args"]["optimizer"], optimizer_used=training["optimizer"],
                  checkpoint=str(out / "weights/best.pt"), platform=validator.platform_rows,
                  scores={k: float(v) for k,v in metrics.items() if k.startswith("metrics/")})
    if per_iou:
        thresholds = np.arange(50, 100, 5)
        np.testing.assert_allclose(validator.iouv.cpu().numpy(), thresholds / 100, atol=1e-6)
        result["iou_percent"] = thresholds.tolist()
        result["ap_by_iou"] = {}
        saved = json.loads((out / "common_validation.json").read_text())
        for name, kind, metric in (("box", "B", validator.metrics.box), ("mask", "M", validator.metrics.seg)):
            ap = np.asarray(metric.all_ap)
            if ap.shape != (1, len(thresholds)) or not np.isfinite(ap).all():
                raise ValueError(f"Invalid per-IoU AP for {out}/{name}: {ap}")
            np.testing.assert_allclose([ap[0,0], ap.mean()],
                                       [saved["scores"][f"metrics/mAP50({kind})"],
                                        saved["scores"][f"metrics/mAP50-95({kind})"]], rtol=0, atol=1e-8)
            result["ap_by_iou"][name] = ap[0].tolist()
    save_json(path, result)
    del validator, loader
    torch.cuda.empty_cache()
    return result


def report(rows, directory=STUDY, budgets=(20,50)):
    if not rows:
        return
    columns = ("seed", "budget", "method", "optimizer_setting", "optimizer_used", "checkpoint")
    write_rows(directory / "results.csv", [{k: r[k] for k in columns} | r["scores"] for r in rows])
    write_rows(directory / "platform_results.csv", [{k: r[k] for k in ("seed","budget","method")} | p
                                               for r in rows for p in r["platform"]])
    groups = defaultdict(list)
    for row in rows:
        groups[(row["budget"], row["method"])].append(row)
    averages = []
    for (budget, method), runs in groups.items():
        for metric in runs[0]["scores"]:
            values = [run["scores"][metric] for run in runs]
            averages.append(dict(budget=budget, method=method, metric=metric, repeats=len(values),
                                 mean=statistics.mean(values), sd=statistics.stdev(values) if len(values)>1 else ""))
    write_rows(directory / "mean_scores.csv", averages)
    if len(rows) != (2*len(budgets)+1)*len(SEEDS):
        return
    from scipy.stats import t
    lookup = {(r["seed"],r["budget"],r["method"]):r["scores"]["metrics/mAP50-95(M)"] for r in rows}
    comparisons = []
    contrasts = [(b,"sam",b,"manual") for b in budgets]
    contrasts.extend((b,m,100,"manual") for b in budgets for m in ("manual","sam"))
    if 75 in budgets:
        contrasts.extend((75,m,50,m) for m in ("manual","sam"))
    for test_budget, method, ref_budget, reference in contrasts:
        diffs = [lookup[s,test_budget,method] - lookup[s,ref_budget,reference] for s in SEEDS]
        mean = statistics.mean(diffs)
        lower = mean - t.ppf(0.95, len(diffs)-1) * statistics.stdev(diffs) / len(diffs)**0.5
        comparisons.append(dict(method=method,budget=test_budget,reference=reference,reference_budget=ref_budget,
                                **{f"delta_seed{s}":v for s,v in zip(SEEDS,diffs)},mean_delta=mean,
                                lower_one_sided_95=lower,margin=0.01,within_margin=lower > -0.01))
    write_rows(directory / "paired_comparisons.csv", comparisons)


def run_all(add75=False):
    directory = STUDY / "add75" if add75 else STUDY
    settings = json.loads((directory / "benchmark.json").read_text())
    flags = settings["training_flags"]
    if "--sgd" not in flags:
        raise ValueError("This comparison requires the momentum-SGD benchmark")
    rows = []
    if add75:
        with (STUDY / "results.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                checkpoint = Path(row["checkpoint"])
                saved = json.loads((checkpoint.parent.parent / "common_validation.json").read_text())
                if (not checkpoint.is_file() or saved["optimizer_used"] != "SGD" or
                        float(row["metrics/mAP50-95(M)"]) != saved["scores"]["metrics/mAP50-95(M)"]):
                    raise ValueError(f"Inconsistent baseline evaluation: {checkpoint}")
                rows.append(saved)
        saved_keys = {(r["seed"],r["budget"],r["method"]) for r in rows}
        expected = {(s,b,m) for s in SEEDS for b in (20,50,100) for m in (("manual",) if b==100 else ("manual","sam"))}
        if saved_keys != expected or len(rows) != len(expected):
            raise ValueError("The completed reference study must contain all 15 paired results")
    reused = len(rows)
    report_budgets = (20,50,75) if add75 else (20,50)
    for seed in SEEDS:
        for budget in ((75,) if add75 else (20,50,100)):
            package = package_path(seed,budget)
            for role in (("manual","teacher","sam") if budget < 100 else ("manual",)):
                status = dict(seed=seed, budget=budget, stage=role, completed_segmenters=len(rows)-reused)
                save_json(directory/"progress.json",status)
                print(status, flush=True)
                if role == "sam":
                    generate(package, teacher)
                out = train(package,seed,role,flags)
                if role == "teacher":
                    teacher = out
                else:
                    # Isolate the evaluator's CUDA context from the following training job.
                    execute("run_nested_budgets.py", ["evaluate","--seed",seed,"--budget",budget,
                            "--role",role,"--out",out], package/"logs"/f"{role}-evaluation.log")
                    rows.append(json.loads((out/"common_validation.json").read_text()))
                    report(rows,directory,report_budgets)
    save_json(directory / "progress.json",dict(stage="completed",completed_segmenters=len(rows)-reused))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run","evaluate"))
    cli.add_argument("--seed",type=int,choices=SEEDS)
    cli.add_argument("--budget",type=int,choices=(20,50,75,100))
    cli.add_argument("--add75",action="store_true",help="Run only the three new 75% pairs, and compare to saved baselines.")
    cli.add_argument("--role",choices=("manual","sam"))
    cli.add_argument("--out",type=Path)
    cli.add_argument("--after-benchmark-pid", type=int, help="Wait for this benchmark process to finish before training.")
    args = cli.parse_args()
    if args.stage == "run":
        if args.after_benchmark_pid:
            import psutil
            try:
                benchmark = psutil.Process(args.after_benchmark_pid)
                if not any("benchmark_nested_budgets.py" in part for part in benchmark.cmdline()):
                    raise ValueError("The supplied PID belongs to a different process")
                benchmark.wait()
            except psutil.NoSuchProcess:
                pass
        with FileLock(STUDY / ".pipeline.lock",timeout=0):
            run_all(args.add75)
    else:
        evaluate(package_path(args.seed,args.budget),args.seed,args.role,args.out)
