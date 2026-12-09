"""Create a fixed, platform-stratified holdout and three paired nested label draws."""

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from prepare_stratified_source import original_pairs
from stage_extension import check_pseudo_label, file_hash, link_file, process_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("STRAWBERRY_DATA", ROOT / "data")).resolve()
STUDY = ROOT / "extension_nested"
SEEDS = (42, 43, 44)
VALIDATION_SEED = 2026
PLATFORMS = ("GI", "AI5", "AI10")


def rank(tag, seed, platform, group):
    return hashlib.sha256(f"{tag}|{seed}|{platform}|{group}".encode()).hexdigest()


def quota(total, percent):
    return (total * percent + 50) // 100


def inventory():
    photos = []
    known_hashes = {}
    seen_names = set()
    for platform in PLATFORMS:
        groups = defaultdict(list)
        for partition in ("train", "val"):
            for name, (photo, label) in original_pairs(DATA / platform / platform, partition).items():
                if name in seen_names:
                    raise ValueError(f"Duplicate filename: {name}")
                seen_names.add(name)
                stem, separator, _ = name.lower().partition(".rf.")
                if not separator:
                    raise ValueError(f"Missing export identifier: {name}")
                # Sixteen GI crop names also occur with a numbered filename-copy suffix.
                group = re.sub(r"_png-\d+-_jpg$", "_png_jpg", stem) if platform == "GI" else stem
                image_hash = file_hash(photo).hex()
                if known_hashes.setdefault(image_hash, (platform, group)) != (platform, group):
                    raise ValueError(f"Identical JPEG in multiple crop groups: {name}")
                with Image.open(photo) as im:
                    area = im.width * im.height
                groups[group].append((area, name, photo, label, image_hash))
        for group, views in sorted(groups.items()):
            # Image-only selection, same for all roles and repeats. Prefer an uncropped
            # field of view when a rotated export was clipped. Ties use the filename.
            _, _, photo, label, image_hash = min(views, key=lambda v: (-v[0], v[1]))
            check_pseudo_label(label)
            photos.append(dict(platform=platform, group=group, image=str(photo), label=str(label),
                               image_sha256=image_hash, label_sha256=file_hash(label).hex(),
                               views=sorted(v[1] for v in views)))
    return photos


def memberships(photos, budgets=(20, 50, 100)):
    records = []
    for platform in PLATFORMS:
        images = {p["group"]: p for p in photos if p["platform"] == platform}
        order = sorted(images, key=lambda g: rank("validation", VALIDATION_SEED, platform, g))
        held = set(order[:quota(len(order), 20)])
        for seed in SEEDS:
            train = sorted(images.keys() - held, key=lambda g: rank("labeled", seed, platform, g))
            previous = set()
            for budget in budgets:
                labeled = set(train[:quota(len(train), budget)])
                if not previous <= labeled or held & labeled:
                    raise ValueError("Nested split invariant failed")
                previous = labeled
                internal = set()
                if budget != 100:
                    detector_order = sorted(labeled, key=lambda g: rank("teacher-val", seed, platform, g))
                    internal = set(detector_order[:quota(len(labeled), 20)])
                for group, item in sorted(images.items()):
                    role = "validation" if group in held else "manual" if group in labeled else "unlabeled"
                    teacher = ("val" if group in internal else "train") if budget != 100 and role == "manual" else ""
                    records.append(dict(seed=seed, budget=budget, platform=platform, group=group, role=role,
                                        teacher=teacher, image=Path(item["image"]).name))
    return records


def pairs_for(records, by_name, role):
    return sorted([(Path(by_name[r["image"]]["image"]), Path(by_name[r["image"]]["label"]))
                   for r in records if r["role"] == role], key=lambda pair: pair[0].name)


def package_path(seed, budget):
    directory = STUDY / "add75" if budget == 75 else STUDY
    return directory / f"seed{seed}" / f"budget{budget}"


def prepare(add75=False):
    directory = STUDY / "add75" if add75 else STUDY
    budgets = (75,) if add75 else (20, 50, 100)
    photos = inventory()
    records = memberships(photos, budgets)
    if add75:
        if json.loads((STUDY / "photos.json").read_text()) != photos:
            raise ValueError("Source crop IDs or bytes differ from the completed comparison")
        with (STUDY / "memberships.csv").open(newline="") as stream:
            old = list(csv.DictReader(stream))
        for seed in SEEDS:
            new = [r for r in records if r["seed"] == seed]
            old50 = [r for r in old if r["seed"] == str(seed) and r["budget"] == "50"]
            old100 = [r for r in old if r["seed"] == str(seed) and r["budget"] == "100"]
            def names(rows, role):
                return {r["image"] for r in rows if r["role"] == role}
            if not names(old50, "manual") < names(new, "manual") < names(old100, "manual"):
                raise ValueError(f"Seed {seed}: 75% is not strictly nested")
            if names(old50,"validation") != names(new,"validation") or names(new,"validation") != names(old100,"validation"):
                raise ValueError(f"Seed {seed}: validation membership changed")
    by_name = {Path(p["image"]).name: p for p in photos}
    splits = {(s, b): [r for r in records if (r["seed"], r["budget"]) == (s, b)]
              for s in SEEDS for b in budgets}
    val = {frozenset(r["image"] for r in rows if r["role"] == "validation") for rows in splits.values()}
    if len(val) != 1 or len(by_name) != len(photos):
        raise ValueError("Shared validation or crop uniqueness check failed")
    if directory.exists():
        if json.loads((directory / "photos.json").read_text()) != photos:
            raise ValueError("Published source data changed")
        with (directory / "memberships.csv").open(newline="") as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in records]:
                raise ValueError("Staged assignments changed")
        return
    from stratified_teacher import box_labels
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".nested-") as tmp:
        stage = Path(tmp) / "experiment"
        stage.mkdir()
        boxes = stage / "box_labels"
        boxes.mkdir()
        counts = []
        for (seed, budget), rows in splits.items():
            destination = package_path(seed, budget)
            prefix = stage / destination.relative_to(directory)
            train = pairs_for(rows, by_name, "manual")
            validation = pairs_for(rows, by_name, "validation")
            unlabeled = [r for r in rows if r["role"] == "unlabeled"]
            for plat in PLATFORMS:
                counts.append(dict(seed=seed, budget=budget, platform=plat,
                                   **Counter(r["role"] for r in rows if r["platform"] == plat)))
            process_dataset(prefix / "datasets/run1", destination / "datasets/run1",
                            {"train": train, "val": validation}, create=True)
            if budget == 100:
                continue
            teacher = {"train": [], "val": []}
            for row in rows:
                if row["teacher"]:
                    item = by_name[row["image"]]
                    lab = Path(item["label"])
                    target = boxes / lab.name
                    if not target.exists():
                        lines = [line for line in lab.read_text().splitlines() if line.strip()]
                        target.write_text(box_labels(lab, len(lines)), encoding="utf-8")
                    teacher[row["teacher"]].append((Path(item["image"]), target))
            process_dataset(prefix / "teacher/dataset", destination / "teacher/dataset",
                            {k: sorted(v, key=lambda p: p[0].name) for k,v in teacher.items()}, create=True)
            folder = prefix / "unlabeled/images"
            folder.mkdir(parents=True)
            for row in unlabeled:
                link_file(Path(by_name[row["image"]]["image"]), folder / row["image"])
        (stage / "photos.json").write_text(json.dumps(photos, indent=2), encoding="utf-8")
        with (stage / "memberships.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary = dict(validation_seed=VALIDATION_SEED, training_seeds=SEEDS,
                       sampling_unit="One largest-area exported view per original crop group; ties by filename.",
                       counts=counts)
        (stage / "split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(directory)
    print(f"{len(photos)} crop groups, {len(next(iter(val)))} shared validation crops", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add75", action="store_true", help="Add 75% draws to the completed nested study.")
    prepare(parser.parse_args().add75)
