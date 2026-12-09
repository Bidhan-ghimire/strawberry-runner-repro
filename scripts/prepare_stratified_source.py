"""Build the platform-stratified 20%-label strawberry experiment from the original polygon exports."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path

from stage_extension import check_pseudo_label, file_hash, index_files, labeled_images, link_file


REPO = Path(__file__).resolve().parents[1]
PLATFORMS = {"GI": (1013, 105), "AI5": (1004, 99), "AI10": (1019, 105)}
FIELDS = ("platform", "source_split", "role", "image", "label", "image_sha256",
          "label_sha256", "instances", "previous_role")


def allocate(counts):
    """Apportion round(total / 5) labels using integer arithmetic and largest remainders."""
    quotas = {platform: n // 5 for platform, n in counts.items()}
    target = (sum(counts.values()) + 2) // 5
    remainder_order = sorted(counts, key=lambda platform: (-(counts[platform] % 5), platform))
    for platform in remainder_order[:target - sum(quotas.values())]:
        quotas[platform] += 1
    return quotas


def original_pairs(dataset, split):
    folder = dataset / split
    images = index_files(folder / "images", ".jpg")
    return {image.name: (image, label) for image, label in labeled_images(images, folder / "labels")}


def old_assignments(previous):
    old = {}
    for role, folder in (("L", previous / "labeled/train"), ("U", previous / "unlabeled"), ("val", previous / "val")):
        images = index_files(folder / "images", ".jpg")
        pairs = [(img, None) for img in images.values()] if role == "U" else labeled_images(images, folder / "labels")
        for image, label in pairs:
            if image.name in old:
                raise ValueError(f"Overlapping image in the comparison split: {image}")
            old[image.name] = (role, image, label)
    return old


def collect(data_root, previous, seed):
    combined_root = data_root / "GI_AI5_AI10/GI_AI5_AI10"
    combined = {split: original_pairs(combined_root, split) for split in ("train", "val")}
    old = old_assignments(previous)
    counts = {platform: sizes[0] for platform, sizes in PLATFORMS.items()}
    quotas = allocate(counts)
    records, files = [], {}
    for platform, sizes in PLATFORMS.items():
        for split, expected_count in zip(("train", "val"), sizes):
            pairs = original_pairs(data_root / platform / platform, split)
            if len(pairs) != expected_count:
                raise ValueError(f"Expected {expected_count} {platform}/{split} images, found {len(pairs)}")

            def rank(name):
                key = f"{seed}\0{platform}\0{name}".encode("utf-8")
                return hashlib.sha256(key).digest(), name

            labeled = set(sorted(pairs, key=rank)[:quotas[platform]]) if split == "train" else set()
            for name, (image, label) in sorted(pairs.items()):
                if name in files or name not in combined[split] or name not in old:
                    raise ValueError(f"Duplicate or mismatched export image: {name}")
                integrated_image, integrated_label = combined[split].pop(name)
                old_role, old_image, old_label = old.pop(name)
                if (split == "val") != (old_role == "val"):
                    raise ValueError(f"Official validation membership differs for {name}")
                image_hash, label_hash = file_hash(image), file_hash(label)
                if (image_hash != file_hash(integrated_image) or image_hash != file_hash(old_image)
                        or label_hash != file_hash(integrated_label)
                        or old_label is not None and label_hash != file_hash(old_label)):
                    raise ValueError(f"Image or polygon bytes differ across exports: {name}")
                check_pseudo_label(label)  # Validates class-0 normalized polygons, regardless of origin.
                role = "val" if split == "val" else "L" if name in labeled else "U"
                records.append(dict(platform=platform, source_split=split, role=role, image=name,
                                    label=label.name, image_sha256=image_hash.hex(), label_sha256=label_hash.hex(),
                                    instances=sum(bool(line.strip()) for line in label.read_text().splitlines()),
                                    previous_role=old_role))
                files[name] = image, label
    if old or any(combined.values()):
        raise ValueError("A comparison export contains extra images")
    return records, files


def overlap(records, field):
    by_role = {role: set() for role in ("L", "U", "val")}
    for row in records:
        by_role[row["role"]].add(row[field] if field != "source_stem" else row["image"].split(".rf.")[0])
    return {a + "_" + b: len(by_role[a] & by_role[b]) for a, b in (("L", "U"), ("L", "val"), ("U", "val"))}


def describe(records, data_root, previous, seed):
    stats = {}
    for platform in PLATFORMS:
        subset = [r for r in records if r["platform"] == platform]
        stats[platform] = {}
        for role in ("L", "U", "val"):
            group = [r for r in subset if r["role"] == role]
            stats[platform][role] = {"images": len(group), "polygon_rows": sum(r["instances"] for r in group)}
    content_overlap = overlap(records, "image_sha256")
    stem_overlap = overlap(records, "source_stem")
    if any(group["L_val"] or group["U_val"] for group in (content_overlap, stem_overlap)):
        raise ValueError("Validation shares an exact image or source identifier with training")
    return dict(seed=seed, fraction=0.2, unit="image file", data_export=str(data_root),
                previous_comparison_split=str(previous), by_platform=stats,
                protocol="Allocate nearest integer 20% of the pooled count by platform largest remainders, "
                         "breaking quota ties by platform name. Within each platform take the lowest-ranked "
                         "SHA256 of UTF-8 decimal seed, NUL, platform, NUL, original filename; lexical ties by filename.",
                annotations="Original human YOLO instance polygons. Full training labels live under full/train/labels "
                            "for the full-supervision detector only. U has no student-facing labels.",
                verification="Identical file bytes for all platform vs integrated JPEGs and polygons, and for all "
                             "images and available L/validation polygons vs the previous split.",
                group_overlap={"unique_jpeg_sha256": content_overlap, "source_prefix_before_.rf.": stem_overlap},
                previous_L_retained=sum(r["role"] == r["previous_role"] == "L" for r in records))


def stage(directory, records, files, metadata, create):
    targets = {}
    for row in records:
        image, label = files[row["image"]]
        if row["source_split"] == "train":
            targets[Path("full/train/images") / image.name] = image
            targets[Path("full/train/labels") / label.name] = label
        subset = {"L": "labeled/train", "U": "unlabeled", "val": "val"}[row["role"]]
        targets[Path(subset, "images", image.name)] = image
        if row["role"] != "U":
            targets[Path(subset, "labels", label.name)] = label
    if not create:
        found = {p.relative_to(directory) for p in directory.rglob("*") if p.suffix.lower() in (".jpg", ".txt")}
        if found != targets.keys():
            raise ValueError(f"Existing stage membership differs in {directory}")
    for relpath, src in targets.items():
        dest = directory / relpath
        if create:
            dest.parent.mkdir(parents=True, exist_ok=True)
            link_file(src, dest)
        elif not src.samefile(dest) and file_hash(src) != file_hash(dest):
            raise ValueError(f"Existing stage file differs: {dest}")
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    contents = {"manifest.csv": csv_text.getvalue(), "split.json": json.dumps(metadata, indent=2) + "\n"}
    for name, value in contents.items():
        path = directory / name
        if create:
            path.write_bytes(value.encode("utf-8"))
        elif path.read_bytes() != value.encode("utf-8"):
            raise ValueError(f"Existing manifest differs: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("C:/PhD/strawberry-sam-comparison"))
    parser.add_argument("--previous-source", type=Path)
    parser.add_argument("--output", type=Path, default=REPO / "extension_stratified/source")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    previous = (args.previous_source or data_root / "data/GI_AI5_AI10_20pct_seed42").resolve()
    records, files = collect(data_root, previous, args.seed)
    metadata = describe(records, data_root, previous, args.seed)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        stage(output, records, files, metadata, create=False)
    else:
        with tempfile.TemporaryDirectory(prefix=".stratified-", dir=output.parent) as tmp:
            stage_dir = Path(tmp) / "source"
            stage_dir.mkdir()
            stage(stage_dir, records, files, metadata, create=True)
            try:
                stage_dir.rename(output)
            except FileExistsError:
                stage(output, records, files, metadata, create=False)
    print(output)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
