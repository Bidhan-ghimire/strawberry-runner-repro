"""Evaluate student masks by platform using detections from the full official validation batches."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
import ultralytics
from ultralytics.data.build import build_dataloader
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.utils.metrics import SegmentMetrics
from ultralytics.utils.torch_utils import init_seeds

from prepare_stratified_source import PLATFORMS
from summarize_extension import FRESH_NAMES, fresh_metrics, write_rows
from summarize_splits import STRATIFIED_NAMES
from train_extension_student import EXT, ROOT
from validate_run1_pair import official_dataset, validation_recipe


def platform_map(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["role"] == "val"]
    mapping = {r["image"]: r["platform"] for r in rows}
    expected = {platform: counts[1] for platform, counts in PLATFORMS.items()}
    if len(rows) != len(mapping) or Counter(mapping.values()) != expected:
        raise ValueError(f"Unexpected official validation membership in {path}")
    return mapping


def per_platform_metrics(metrics, image_names, mapping):
    if (len(image_names) != len(mapping) or set(image_names) != set(mapping)
            or any(len(values) != len(image_names) for values in metrics.stats.values())):
        raise ValueError("Per-image matching records do not cover the validation manifest exactly once.")
    rows = []
    for platform in PLATFORMS:
        indices = [i for i, name in enumerate(image_names) if mapping[name] == platform]
        subset = SegmentMetrics(names=metrics.names)
        subset.stats = {k: [values[i] for i in indices] for k, values in metrics.stats.items()}
        # Re-rank all detections within the platform, including false positives on empty images.
        subset.process(plot=False)
        rows.append({"platform": platform, "images": len(indices), "instances": int(subset.nt_per_class.sum()),
                     "mask_mAP50": subset.seg.map50, "mask_mAP50_95": subset.seg.map})
    return rows


class PlatformValidator(SegmentationValidator):
    def __init__(self, mapping, **kwargs):
        super().__init__(**kwargs)
        self.platform_map = mapping
        self.image_names = []

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        self.image_names.extend(Path(path).name for path in batch["im_file"])

    def get_stats(self):
        # The base class clears the per-image statistics after computing the pooled metrics.
        self.platform_rows = per_platform_metrics(self.metrics, self.image_names, self.platform_map)
        return super().get_stats()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "extension_stratified")
    parser.add_argument("--previous-root", type=Path, default=EXT)
    parser.add_argument("--which", choices=("both", "previous", "stratified"), default="both")
    parser.add_argument("--check-only", action="store_true", help="Check the shared dataset and requested checkpoints on CPU.")
    parser.add_argument("--out", type=Path, help="Default: <study-root>/validation/platform_<which>.csv")
    cli = parser.parse_args()
    root, previous = cli.study_root.resolve(), cli.previous_root.resolve()
    out = cli.out or root / "validation" / f"platform_{cli.which}.csv"
    if ultralytics.__version__ != "8.4.9":
        raise ValueError("Platform evaluation uses the Ultralytics 8.4.9 validator and matching statistics.")
    mapping = platform_map(root / "source/manifest.csv")
    # Fix one pooled loader recipe and data source for all six checkpoints.
    args, batch = validation_recipe(previous / "training" / FRESH_NAMES[0] / "args.yaml",
                                    previous / "datasets/run1/data.yaml")
    cfg, dataset, _ = official_dataset(args, batch)
    names = [Path(path).name for path in dataset.im_files]
    if len(names) != len(mapping) or set(names) != set(mapping):
        raise ValueError("The reference validation dataset does not match the platform manifest.")
    checkpoints = []
    for split, path, runs in (("previous", previous, FRESH_NAMES), ("stratified", root, STRATIFIED_NAMES)):
        if cli.which not in ("both", split):
            continue
        for number, name in enumerate(runs, 1):
            info = fresh_metrics(path / "training", name, number)
            if info["status"] != "completed":
                raise ValueError(f"{split} Run {number}: {info['reason']}")
            checkpoints.append((split, number, info["checkpoint"]))
    print(f"309 images / 531 runners; validation batches of {batch}; {dict(Counter(mapping.values()))}")
    if cli.check_only:
        print(f"Verified {len(checkpoints)} completed checkpoints.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Standalone FP16 evaluation requires CUDA.")
    init_seeds(args["seed"], deterministic=args["deterministic"])
    rows = []
    for split, number, checkpoint in checkpoints:
        loader = build_dataloader(dataset, batch=batch, workers=0, shuffle=False, rank=-1, drop_last=False)
        validator = PlatformValidator(mapping, dataloader=loader, args=cfg, save_dir=out.parent)
        pooled = validator(model=Path(checkpoint))
        if not validator.args.half or validator.image_names != names:
            raise RuntimeError("Standalone precision or pooled validation ordering changed.")
        print(f"{split} Run {number}, pooled standalone mask mAP50–95: {pooled['metrics/mAP50-95(M)']:.6f}")
        rows.extend({"split": split, "run": number, **row} for row in validator.platform_rows)
        del validator, loader
    write_rows(out, rows)
    print(out.resolve())


if __name__ == "__main__":
    main()
