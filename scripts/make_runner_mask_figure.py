"""Render seed-42 runner predictions for one validation image from each platform."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

from prepare_nested_budgets import STUDY, package_path

ROOT = Path(__file__).resolve().parents[1]
FIGURE_IMAGES = (
    ("GI", "cropped_20231220_R1B2_east_125_22-3-18_png_jpg.rf.4705824c5479e64d5158edc5e256a2c2.jpg"),
    ("AI5", "DJI_20241216125330_0111_D_crop_36_jpg.rf.0b6cca12de7d81d5be2668fd679fff32.jpg"),
    ("AI10", "20240220_R1B2_169_22-93-147_jpg.rf.b4d575fcf99912da6d9d2f408c08d50f.jpg"),
)
HUMAN_SHARE_BY_COLUMN = {f"{100 - share}% SAM": share for share in (20, 50, 75)}
SEED = 42
CONFIDENCE = 0.25


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select_images(study):
    members = [r for r in rows(study / "memberships.csv")
               if r["seed"] == str(SEED) and r["budget"] == "20" and r["role"] == "validation"]
    assert len({r["image"] for r in members}) == len(members) == 272
    by_platform_and_name = {(r["platform"], r["image"]): r for r in members}
    return [by_platform_and_name[key] for key in FIGURE_IMAGES]


def human_mask(label, size):
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if parts:
            assert parts[0] == "0" and len(parts) >= 7
            xy = np.asarray(parts[1:], dtype=np.float64).reshape(-1, 2)
            assert np.all((0 <= xy) & (xy <= 1))
            points = np.rint(xy * size).astype(np.int32)
            cv2.fillPoly(mask, [points], 255)
    return mask


def predict(study, examples, directory, device):
    runs = rows(study / "add75/results.csv")
    checkpoints = {}
    for column, human_share in HUMAN_SHARE_BY_COLUMN.items():
        run, = [r for r in runs if (r["seed"], r["budget"], r["method"]) == (str(SEED), str(human_share), "sam")]
        recorded = Path(run["checkpoint"].replace(chr(92), "/"))
        package = package_path(SEED, human_share).relative_to(STUDY)
        relative_checkpoint = package / "training" / Path(*recorded.parts[-3:])
        checkpoint = study / relative_checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        checkpoints[column] = relative_checkpoint.as_posix()
        model = YOLO(str(checkpoint), task="segment")
        for ex in examples:
            path = directory / "images" / ex["image"]
            pred, = model.predict(str(path), device=device, imgsz=320, conf=CONFIDENCE,
                                  iou=.7, max_det=300, retina_masks=True, rect=False,
                                  half=device != "cpu", verbose=False, save=False)
            assert pred.orig_shape == ex["ground_truth"].shape
            if pred.masks is None:
                assert len(pred.boxes) == 0
                mask = np.zeros(pred.orig_shape, dtype=np.uint8)
            else:
                assert (pred.boxes.cls == 0).all() and len(pred.masks.data) == len(pred.boxes)
                mask = pred.masks.data.bool().any(dim=0).cpu().numpy().astype(np.uint8) * 255
            assert mask.shape == ex["ground_truth"].shape
            ex[column] = mask
    return checkpoints


def render(examples, output):
    headings = ("Original image", "Ground truth", *HUMAN_SHARE_BY_COLUMN)
    row_heights = [ex["rgb"].shape[0] / ex["rgb"].shape[1] for ex in examples]
    fig, axes = plt.subplots(len(examples), len(headings), figsize=(11, 6.3), squeeze=False,
                             gridspec_kw={"height_ratios": row_heights})
    fig.subplots_adjust(left=.069, right=.997, top=.90, bottom=.015, wspace=.055, hspace=.05)
    for ax, heading in zip(axes[0], headings):
        ax.set_title(heading, fontsize=13, fontweight="bold", pad=21, color="#193c35")
        if heading in HUMAN_SHARE_BY_COLUMN:
            ax.annotate(f"({HUMAN_SHARE_BY_COLUMN[heading]}% human)", xy=(.5, 1),
                        xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11, color="#354d48")
    for ex, row in zip(examples, axes):
        for ax, field in zip(row, ("rgb", "ground_truth", *HUMAN_SHARE_BY_COLUMN)):
            ax.imshow(ex[field], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        row[0].set_ylabel(ex["platform"], rotation=0, ha="right", va="center", labelpad=6,
                          fontsize=11, fontweight="bold", color="#193c35")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=ROOT / "extension_nested")
    cli.add_argument("--out", type=Path, default=ROOT / "docs/figures/runner-validation-by-platform.png")
    cli.add_argument("--device", default="0")
    args = cli.parse_args()
    directory = args.study / f"seed{SEED}/budget20/datasets/run1/val"
    examples = select_images(args.study)
    for ex in examples:
        with Image.open(directory / "images" / ex["image"]) as im:
            ex["rgb"] = np.asarray(im.convert("RGB"))
            ex["ground_truth"] = human_mask(directory / "labels" / Path(ex["image"]).with_suffix(".txt"), im.size)
    checkpoints = predict(args.study, examples, directory, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render(examples, args.out)
    records = [dict(platform=e["platform"], image=e["image"], width=e["rgb"].shape[1], height=e["rgb"].shape[0],
                    foreground_pixels={k: int(np.count_nonzero(e[k])) for k in ("ground_truth", *HUMAN_SHARE_BY_COLUMN)})
               for e in examples]
    args.out.with_suffix(".json").write_text(json.dumps(dict(seed=SEED, confidence=CONFIDENCE,
        nms_iou=.7, image_size=320, device=args.device, checkpoints=checkpoints, examples=records), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
