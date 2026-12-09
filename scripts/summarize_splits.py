"""Export the three student results and compare L/U splits on the same official validation set."""

import argparse
import hashlib
from pathlib import Path

from summarize_extension import FRESH_NAMES, METRICS, fresh_metrics, write_rows
from train_extension_student import EXT, ROOT


RUN_COLUMNS = ("run1_yolo_alone", "run2_sam_20pct_detector", "run3_sam_full_label_detector")
STRATIFIED_NAMES = ("run1-stratified", "run2-stratified", "run3-stratified")
METRIC_NAMES = ("box_precision", "box_recall", "box_mAP50", "box_mAP50_95",
                "mask_precision", "mask_recall", "mask_mAP50", "mask_mAP50_95")


def validation_fingerprint(dataset):
    """Identify the staged validation images, labels, and their order."""
    digest = hashlib.sha256()
    entries = (dataset / "val.txt").read_text(encoding="utf-8-sig").splitlines()
    if len(entries) != 309 or len(set(entries)) != len(entries):
        raise ValueError(f"Expected the 309 unique official validation images in {dataset}")
    for entry in entries:
        image = dataset / entry
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        digest.update(image.name.encode("utf-8") + b"\0")
        for path in (image, label):
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def load_students(study_root, names):
    runs = []
    for number, name in enumerate(names, 1):
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Invalid student directory name: {name!r}")
        result = fresh_metrics(study_root / "training", name, number)
        if result["status"] != "completed":
            raise ValueError(f"{study_root.name}/{name}: {result['reason']}")
        result["val_hash"] = validation_fingerprint(study_root / "datasets" / f"run{number}")
        runs.append(result)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "extension_stratified")
    parser.add_argument("--run-names", nargs=3, default=STRATIFIED_NAMES, metavar=("RUN1", "RUN2", "RUN3"))
    parser.add_argument("--previous-root", type=Path, default=EXT, help="Study with the previous L/U selection.")
    parser.add_argument("--previous-run-names", nargs=3, default=FRESH_NAMES, metavar=("RUN1", "RUN2", "RUN3"))
    parser.add_argument("--out", type=Path, help="Default: <study-root>/student_validation.csv")
    parser.add_argument("--comparison-out", type=Path, help="Default: <study-root>/split_comparison.csv")
    args = parser.parse_args()
    root = args.study_root.resolve()
    previous_root = args.previous_root.resolve()
    out = args.out or root / "student_validation.csv"
    comparison_out = args.comparison_out or root / "split_comparison.csv"
    if out.resolve() == comparison_out.resolve():
        parser.error("The result and comparison CSVs need distinct paths.")
    current = load_students(root, args.run_names)
    previous = load_students(previous_root, args.previous_run_names)
    if len({r["val_hash"] for r in (*current, *previous)}) != 1:
        raise ValueError("The validation images, labels or their order differ across the student runs.")
    scores = []
    comparisons = []
    for label, key in zip(METRIC_NAMES, METRICS, strict=True):
        score_row = {"metric": label}
        for number, (column, new, old) in enumerate(zip(RUN_COLUMNS, current, previous, strict=True), 1):
            value, reference = new["scores"][key], old["scores"][key]
            score_row[column] = value
            comparisons.append({"metric": label, "run": number, "current_split": root.name,
                                "current_best": value, "previous_split": previous_root.name,
                                "previous_best": reference, "current_minus_previous": value - reference,
                                "current_checkpoint": new["checkpoint"], "previous_checkpoint": old["checkpoint"],
                                "validation_sha256": new["val_hash"]})
        scores.append(score_row)
    write_rows(out, scores)
    write_rows(comparison_out, comparisons)
    print(out.resolve())
    print(comparison_out.resolve())


if __name__ == "__main__":
    main()
