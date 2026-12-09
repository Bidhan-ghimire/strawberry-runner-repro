"""Stage the original seed-42 split for a SAM-assisted YOLO segmentation run."""

import argparse
import errno
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path


SOURCE = Path("C:/PhD/strawberry-sam-comparison/data/GI_AI5_AI10_20pct_seed42")
OUTPUT = Path(__file__).resolve().parents[1] / "extension_large"


def index_files(folder, suffix):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() == suffix:
            key = path.stem.casefold()
            if key in files:
                raise ValueError(f"Filename collision: {files[key]} and {path}")
            files[key] = path
    return files


def labeled_images(images, folder):
    labels = index_files(folder, ".txt")
    if images.keys() != labels.keys():
        raise ValueError(f"{folder}: {len(images.keys() - labels.keys())} missing labels, "
                         f"{len(labels.keys() - images.keys())} labels without images")
    return [(image, labels[key]) for key, image in images.items()]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).digest()


def check_pseudo_label(path):
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        tokens = line.split()
        if tokens[0] != "0" or len(tokens) < 7 or len(tokens) % 2 != 1:
            raise ValueError(f"Expected one class-0 polygon: {path}, line {line_number}")
        coords = [float(value) for value in tokens[1:]]
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in coords):
            raise ValueError(f"Invalid normalized polygon coordinate: {path}, line {line_number}")


def assemble(source, pseudo_labels):
    labeled = index_files(source / "labeled/train/images", ".jpg")
    unlabeled = index_files(source / "unlabeled/images", ".jpg")
    validation = index_files(source / "val/images", ".jpg")
    counts = (len(labeled), len(unlabeled), len(validation))
    if counts != (607, 2429, 309):
        raise ValueError(f"Unexpected original L, U and validation image counts: {counts}")
    if (labeled.keys() & unlabeled.keys() or labeled.keys() & validation.keys()
            or unlabeled.keys() & validation.keys()):
        raise ValueError("Image stems overlap across the recovered splits.")
    train = labeled_images(labeled, source / "labeled/train/labels")
    val = labeled_images(validation, source / "val/labels")
    if pseudo_labels is not None:
        pseudo = labeled_images(unlabeled, pseudo_labels)
        for _, label in pseudo:
            check_pseudo_label(label)
        train.extend(pseudo)
    val_hashes = {file_hash(image) for image, _ in val}
    for image, _ in train:
        if file_hash(image) in val_hashes:
            raise ValueError(f"Training image duplicates validation image content: {image}")
    return {"train": sorted(train, key=lambda pair: pair[0].name),
            "val": sorted(val, key=lambda pair: pair[0].name)}


def link_file(source, target):
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EACCES, errno.EPERM, errno.ENOTSUP):
            raise
        shutil.copyfile(source, target)
    if target.stat().st_size != source.stat().st_size:
        raise OSError(f"Incomplete staged file: {target}")


def process_dataset(directory, final, splits, create):
    def metadata(path, content):
        if create:
            path.write_text(content, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing stage has different metadata: {path}")

    for subset, pairs in splits.items():
        for item, name in enumerate(("images", "labels")):
            folder = directory / subset / name
            if create:
                folder.mkdir(parents=True)
            elif {p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".txt")} != {
                    source[item].name for source in pairs}:
                raise ValueError(f"Existing stage has different membership: {folder}")
            for pair in pairs:
                source = pair[item]
                target = folder / source.name
                if create:
                    link_file(source, target)
                elif not target.samefile(source) and (target.stat().st_size != source.stat().st_size
                                                      or file_hash(target) != file_hash(source)):
                    raise ValueError(f"Existing staged file differs from source: {target}")
        lines = [f"./{subset}/images/{image.name}" for image, _ in pairs]
        metadata(directory / f"{subset}.txt", "\n".join(lines) + "\n")
    yaml = (f"path: {json.dumps(final.as_posix())}\ntrain: train.txt\nval: val.txt\n"
            "names:\n  0: runner\n")
    metadata(directory / "data.yaml", yaml)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--pseudo-labels", type=Path,
                        help="Run 2 or 3 labels/ directory with one .txt per unlabeled image.")
    args = parser.parse_args()
    if (args.run == 1) != (args.pseudo_labels is None):
        parser.error("Run 1 uses manual labels only. Runs 2 and 3 require --pseudo-labels.")
    splits = assemble(args.source.resolve(), args.pseudo_labels)
    datasets = args.output_root.resolve() / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    final = datasets / f"run{args.run}"
    if final.exists():
        process_dataset(final, final, splits, create=False)
    else:
        with tempfile.TemporaryDirectory(dir=datasets, prefix=f".run{args.run}-") as tmp:
            stage = Path(tmp) / final.name
            process_dataset(stage, final, splits, create=True)
            try:
                stage.rename(final)
            except FileExistsError:
                process_dataset(final, final, splits, create=False)
    print(f"{final / 'data.yaml'} (train={len(splits['train'])}, val={len(splits['val'])})")


if __name__ == "__main__":
    main()
