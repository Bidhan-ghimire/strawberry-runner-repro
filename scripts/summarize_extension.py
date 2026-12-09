"""Compare stored validation metrics from trusted historical and completed fresh best.pt files."""

import argparse
import csv
import json
import os
import tempfile
from decimal import Decimal
from pathlib import Path

from train_extension_student import EXT, ORIGINAL, RUN_NAMES


METRICS = tuple(f"metrics/{name}({kind})" for kind in ("B", "M")
                for name in ("precision", "recall", "mAP50", "mAP50-95"))
FRESH_NAMES = ("run1-large-study", "run2-large-study", "run3-large-study")


def checkpoint_metrics(path):
    import torch

    # The archived and locally trained Ultralytics files contain model objects.
    # Map storage to CPU and mmap it. Only metadata leaves this function.
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    scores = {key: Decimal(str(checkpoint["train_metrics"][key])) for key in METRICS}
    if any(not score.is_finite() or not 0 <= score <= 1 for score in scores.values()):
        raise ValueError(f"Invalid checkpoint validation metrics in {path}")
    history = checkpoint.get("train_results") or {}
    epochs = history.get("epoch") or []
    # Ultralytics strips epoch from best.pt. Match all eight saved metrics to
    # one history row when available. A tied or absent row is left unspecified.
    matched = []
    if epochs and all(len(history.get(key, [])) == len(epochs) for key in METRICS):
        matched = [epoch for i, epoch in enumerate(epochs)
                   if all(Decimal(str(history[key][i])) == value for key, value in scores.items())]
    args = checkpoint.get("train_args") or {}
    return {"scores": scores, "best_epoch": matched[0] if len(matched) == 1 else None,
            "last_logged_epoch": epochs[-1] if epochs else None, "epoch_cap": args.get("epochs"),
            "patience": args.get("patience")}


def fresh_metrics(training_root, name, run):
    directory = training_root / name
    checkpoint_path = directory / "weights" / "best.pt"
    audit_path = directory / "audit.json"
    info = {"status": "pending", "checkpoint": str(checkpoint_path), "audit": str(audit_path)}
    if not audit_path.is_file():
        return info | {"reason": "audit missing"}
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    options = audit.get("options") or {}
    if options.get("run") != run or options.get("name") != name:
        return info | {"reason": "audit run or name does not match requested study"}
    if "probe_epochs" not in options or options["probe_epochs"] is not None:
        return info | {"reason": "probe or unidentified run type"}
    if audit.get("status") != "completed":
        return info | {"reason": f"audit status: {audit.get('status', 'missing')}"}
    if not checkpoint_path.is_file():
        return info | {"reason": "completed audit, best checkpoint missing"}
    epochs = audit.get("epochs") or []
    if not epochs or any(e.get("epoch") != i or "epoch_wall_s" not in e
                         for i, e in enumerate(epochs, start=1)):
        return info | {"reason": "completed audit, epoch log incomplete"}
    result = checkpoint_metrics(checkpoint_path)
    if result["last_logged_epoch"] != len(epochs):
        return info | {"reason": "checkpoint history and completed audit disagree on final epoch"}
    return info | result | {"status": "completed", "reason": "", "epochs": len(epochs),
                            "optimizer_updates": epochs[-1].get("optimizer_steps_total"),
                            "train_call_wall_s": audit.get("train_call_wall_s")}


def comparison(value, reference, label, tolerance):
    delta = value - reference if value is not None and reference is not None else None
    return {f"delta_vs_{label}": delta, f"abs_delta_vs_{label}": abs(delta) if delta is not None else None,
            f"within_tolerance_vs_{label}": (abs(delta) <= tolerance) if delta is not None else None}


def rows_for_study(original_root, training_root, fresh_names, tolerance):
    fresh = [fresh_metrics(training_root, name, run) for run, name in enumerate(fresh_names, 1)]
    baseline = fresh[0].get("scores", {})
    rows = []
    for run, (original_name, name, new) in enumerate(zip(RUN_NAMES, fresh_names, fresh), 1):
        path = original_root / original_name / "weights" / "best.pt"
        original = checkpoint_metrics(path)
        for key in METRICS:
            old, value, base = original["scores"][key], new.get("scores", {}).get(key), baseline.get(key)
            rows.append({
                "run": run, "fresh_name": name, "status": new["status"], "reason": new["reason"],
                "checkpoint_field": f"train_metrics[{key!r}]", "metric": key, "archived_best": old,
                "fresh_best": value, "fresh_run1_best": base, "absolute_tolerance": tolerance,
                **comparison(value, old, "same_archived_run", tolerance),
                **comparison(value, base, "fresh_run1", tolerance),
                "archived_best_epoch": original["best_epoch"], "archived_last_logged_epoch": original["last_logged_epoch"],
                "archived_epoch_cap": original["epoch_cap"], "archived_patience": original["patience"],
                "fresh_best_epoch": new.get("best_epoch"), "fresh_completed_epochs": new.get("epochs"),
                "fresh_optimizer_updates": new.get("optimizer_updates"), "fresh_train_call_wall_s": new.get("train_call_wall_s"),
                "archived_checkpoint": str(path), "fresh_checkpoint": new["checkpoint"],
                "fresh_audit": new["audit"], "fresh_run1_checkpoint": fresh[0]["checkpoint"],
            })
    return rows


def write_rows(path, rows):
    """Replace the output after the full CSV has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", encoding="utf-8",
                                         newline="", delete=False)
    stage = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-root", type=Path, default=ORIGINAL, help="Trusted archived segment directory")
    parser.add_argument("--training-root", type=Path, default=EXT / "training", help="Trusted fresh training directory")
    parser.add_argument("--run-names", nargs=3, default=FRESH_NAMES, metavar=("RUN1", "RUN2", "RUN3"))
    parser.add_argument("--tolerance", type=Decimal, default=Decimal("0.01"), help="Inclusive absolute metric tolerance")
    parser.add_argument("--out", type=Path, default=EXT / "results.csv")
    args = parser.parse_args()
    if not args.tolerance.is_finite() or not 0 <= args.tolerance <= 1:
        parser.error("--tolerance must be between 0 and 1")
    if len(set(args.run_names)) != 3 or any(Path(n).name != n or n in ("", ".", "..") for n in args.run_names):
        parser.error("Supply a distinct study folder name for each run.")
    rows = rows_for_study(args.historical_root.resolve(), args.training_root.resolve(), args.run_names, args.tolerance)
    write_rows(args.out, rows)
    for row in rows:
        if row["metric"] == "metrics/mAP50-95(M)":
            result = row["fresh_best"] if row["status"] == "completed" else row["reason"]
            print(f"Run {row['run']} mask mAP50-95: archived {row['archived_best']}, fresh {result}")
    print(args.out)


if __name__ == "__main__":
    main()
