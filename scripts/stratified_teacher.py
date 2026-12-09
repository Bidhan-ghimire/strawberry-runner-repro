"""Prepare or train the seed-42 YOLO11x box detector using only the stratified L images."""

import argparse
import csv
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from stage_extension import file_hash, index_files, labeled_images, process_dataset
from train_extension_student import save_json


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "extension_stratified"
RECIPE = Path("C:/from external drive/Strawberry Runner Model weights/detect/"
              "run2_teacher_yolo11x_det_L20_seed42/weights/best.pt")
INITIAL = ROOT / "weights/yolo11x.pt"
INITIAL_SHA256 = "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24"
DOMAINS = {"GI": 202, "AI5": 201, "AI10": 204}
# Largest remainder allocation of 20% of the 607 L files gives 121 held out.
HOLDOUT = {"GI": 40, "AI5": 40, "AI10": 41}


def source_id(name):
    return Path(name).stem.split(".rf.", 1)[0].casefold()


def internal_validation(records):
    """Keep every available augmentation of a source photo on one side of this split."""
    by_domain = defaultdict(lambda: defaultdict(list))
    for row in records:
        by_domain[row["platform"]][source_id(row["image"])].append(row["image"])
    selected = set()
    rng = random.Random(42)
    for domain, target in HOLDOUT.items():
        groups = list(sorted(by_domain[domain].items()))
        rng.shuffle(groups)
        # Find the first combination of whole source-photo groups matching the image quota.
        paths = {0: ()}
        for group, names in groups:
            for count, prior in list(paths.items()):
                size = count + len(names)
                if size <= target and size not in paths:
                    paths[size] = prior + (group,)
            if target in paths:
                break
        if target not in paths:
            raise ValueError(f"No exact group-disjoint holdout of {target} images for {domain}")
        for group in paths[target]:
            selected.update(by_domain[domain][group])
    train_ids = {source_id(row["image"]) for row in records if row["image"] not in selected}
    if train_ids.intersection(source_id(name) for name in selected):
        raise ValueError("A training source photo is present in the internal detector validation set.")
    return selected


def box_labels(label, expected_instances):
    import numpy as np
    from ultralytics.utils.ops import segments2boxes

    segments = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        tokens = line.split()
        if tokens[0] != "0" or len(tokens) < 7 or len(tokens) % 2 == 0:
            raise ValueError(f"Invalid class or polygon in {label}")
        polygon = np.asarray(tokens[1:], dtype=np.float32).reshape(-1, 2)
        if not np.isfinite(polygon).all() or polygon.min() < 0 or polygon.max() > 1:
            raise ValueError(f"Out-of-bounds polygon in {label}")
        segments.append(polygon)
    if len(segments) != expected_instances:
        raise ValueError(f"Polygon count disagrees with manifest: {label}")
    if not segments:
        return ""
    boxes = segments2boxes(segments)
    if (boxes[:, 2:] <= 0).any():
        raise ValueError(f"Degenerate bounding box in {label}")
    # Nine significant digits round-trip the original float32 loader coordinates.
    return "".join("0 " + " ".join(f"{v:.9g}" for v in box) + "\n" for box in boxes)


def prepare(study):
    source = study / "source"
    manifest = source / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        records = [row for row in csv.DictReader(stream) if row["role"] == "L"]
    if Counter(row["platform"] for row in records) != DOMAINS or any(row["source_split"] != "train" for row in records):
        raise ValueError("Unexpected outer training membership or platform counts in L")
    entries = {row["image"]: row for row in records}
    folder = source / "labeled/train"
    pairs = labeled_images(index_files(folder / "images", ".jpg"), folder / "labels")
    if len(entries) != len(records) or set(entries) != {image.name for image, _ in pairs}:
        raise ValueError("L manifest and labeled image directory disagree")
    val_names = internal_validation(records)
    teacher = study / "teacher"
    teacher.mkdir(parents=True, exist_ok=True)
    final = teacher / "dataset"
    with tempfile.TemporaryDirectory(dir=teacher, prefix=".staging-") as tmp:
        boxes = Path(tmp) / "boxes"
        boxes.mkdir()
        splits = {"train": [], "val": []}
        for image, label in pairs:
            row = entries[image.name]
            if (label.name != row["label"] or file_hash(label).hex() != row["label_sha256"]
                    or file_hash(image).hex() != row["image_sha256"]):
                raise ValueError(f"Source differs from outer manifest: {image}")
            target = boxes / label.name
            target.write_text(box_labels(label, int(row["instances"])), encoding="utf-8")
            subset = "val" if image.name in val_names else "train"
            splits[subset].append((image, target))
        spec = {
            "outer_manifest_sha256": file_hash(manifest).hex(), "seed": 42,
            "members": "L only, originally from the official training split",
            "policy": "Reconstructed 80/20 internal split; stratified by platform and grouped by pre-.rf. source ID.",
            "val_by_platform": HOLDOUT, "total_by_platform": DOMAINS,
            "instance_rows": {part: sum(int(entries[i.name]["instances"]) for i, _ in items)
                              for part, items in splits.items()},
        }
        if not final.exists():
            stage = Path(tmp) / "dataset"
            process_dataset(stage, final, splits, create=True)
            save_json(stage / "split.json", spec)
            try:
                stage.rename(final)
            except FileExistsError:
                pass
        process_dataset(final, final, splits, create=False)
        if json.loads((final / "split.json").read_text(encoding="utf-8")) != spec:
            raise ValueError("Existing teacher split metadata differs from the requested split.")
    return final / "data.yaml"


def train(study, data, recipe, initial):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data import build_dataloader
    from ultralytics.models.yolo.detect import DetectionTrainer

    if file_hash(initial).hex() != INITIAL_SHA256:
        raise ValueError(f"Expected the official Ultralytics v8.4.0 YOLO11x COCO detection weights: {initial}")
    archived = torch.load(recipe, map_location="cpu", weights_only=False, mmap=True)
    args = dict(archived["train_args"])
    shared = dict(model="yolo11x.pt", task="detect", name="run2_teacher_yolo11x_det_L20_seed42",
                  epochs=1000, patience=20, batch=32, nbs=64, workers=8, imgsz=320, seed=42,
                  deterministic=True, optimizer="auto", amp=True, resume=False)
    if archived["version"] != ultralytics.__version__ or any(args.get(k) != v for k, v in shared.items()):
        raise ValueError(f"Unexpected teacher recipe or Ultralytics version in {recipe}")
    del archived
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device 0 is required for the detector training recipe.")

    class TeacherTrainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "val":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            # Evaluation uses the original deterministic rectangular batches without Windows worker copies.
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            return build_dataloader(dataset, batch=batch_size, workers=0, shuffle=False, rank=rank, drop_last=False)

    run = study / "teacher/run2"
    run.mkdir(exist_ok=False)
    args.update(model=str(initial), data=str(data), project=str(run.parent), name=run.name, device=0, exist_ok=True)
    audit = dict(status="starting", source_recipe=str(recipe), source_recipe_sha256=file_hash(recipe).hex(),
                 initialization=str(initial), initialization_sha256=INITIAL_SHA256, train_args=args)
    path = run / "audit.json"
    save_json(path, audit)

    def start(trainer):
        audit.update(status="training", batches=len(trainer.train_loader), optimizer=type(trainer.optimizer).__name__,
                     train_workers=trainer.train_loader.num_workers, val_workers=trainer.test_loader.num_workers,
                     images_train=len(trainer.train_loader.dataset), images_val=len(trainer.test_loader.dataset))
        if (audit["images_train"], audit["images_val"], audit["batches"], audit["optimizer"]) != (486, 121, 16, "AdamW"):
            raise ValueError(f"Unexpected detector update schedule or training population: {audit}")
        save_json(path, audit)

    begin = perf_counter()
    try:
        model = YOLO(str(initial))
        model.add_callback("on_train_start", start)
        model.train(trainer=TeacherTrainer, **args)
        best = run / "weights/best.pt"
        if not best.is_file():
            raise FileNotFoundError(best)
        audit.update(status="completed", best=str(best), best_sha256=file_hash(best).hex())
    except BaseException as error:
        audit.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        audit["train_wall_s"] = perf_counter() - begin
        save_json(path, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train"])
    parser.add_argument("--study-root", type=Path, default=STUDY)
    parser.add_argument("--recipe", type=Path, default=RECIPE, help="Trusted archived teacher checkpoint for settings.")
    parser.add_argument("--initial", type=Path, default=INITIAL, help="Official v8.4.0 YOLO11x detection COCO weights.")
    options = parser.parse_args()
    study = options.study_root.resolve()
    data = prepare(study)
    print(f"{data} (486 training images, 121 internal validation images)", flush=True)
    if options.action == "train":
        train(study, data, options.recipe.resolve(), options.initial.resolve())


if __name__ == "__main__":
    main()
