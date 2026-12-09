"""Compare both Run 1 best checkpoints with the same final-evaluation loader and precision."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1] / "extension_large"
FRESH = ROOT / "training/run1-large-study"
ARCHIVED = Path("C:/from external drive/Strawberry Runner Model weights") / (
    "segment/sam_run1_yolo11x_seg_L20_seed42/weights/best.pt")
DATA = ROOT / "datasets/run1/data.yaml"
KEY = "metrics/mAP50-95(M)"


def validation_recipe(args_path, data_path):
    args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    batch = 2 * args["batch"]
    args.update(data=str(data_path), device="0", workers=0, half=bool(args["amp"]), split="val",
                mode="val", plots=False, compile=False)
    return args, batch


def official_dataset(args, batch):
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    cfg = get_cfg(overrides=args)
    data = check_det_dataset(args["data"], autodownload=False)
    dataset = build_yolo_dataset(cfg, data["val"], batch, data, mode="val", rect=True, stride=32)
    count = sum(len(sample["cls"]) for sample in dataset.labels)
    if len(dataset) != 309 or count != 531:
        raise ValueError(f"Loaded {len(dataset)} images and {count} instances; expected 309 and 531.")
    return cfg, dataset, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "validation/run1_pair.json")
    parser.add_argument("--check-only", action="store_true", help="Inspect paths and settings without loading any model.")
    options = parser.parse_args()
    args, batch = validation_recipe(FRESH / "args.yaml", DATA)
    inputs = {"archived": ARCHIVED, "fresh": FRESH / "weights/best.pt"}
    for path in (*inputs.values(), DATA):
        if not path.is_file():
            raise FileNotFoundError(path)
    data_cfg = yaml.safe_load(DATA.read_text(encoding="utf-8"))
    manifest = Path(data_cfg["path"]) / data_cfg["val"]
    lines = manifest.read_text(encoding="utf-8").splitlines()
    if len(lines) != 309 or len(set(lines)) != 309:
        raise ValueError("Expected 309 unique validation images.")
    report = dict(data=str(DATA), image_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  images=len(lines), batch=batch, imgsz=args["imgsz"], rect=True, half=args["half"],
                  conf=0.001 if args["conf"] is None else args["conf"], nms_iou=args["iou"],
                  max_det=args["max_det"], mask_ratio=args["mask_ratio"], overlap_mask=args["overlap_mask"],
                  checkpoints={k: str(p) for k, p in inputs.items()})
    print(json.dumps(report, indent=2), flush=True)
    if options.check_only:
        return

    import torch
    import ultralytics
    from ultralytics.data.build import build_dataloader
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    from ultralytics.utils.torch_utils import init_seeds

    if ultralytics.__version__ != "8.4.9" or not torch.cuda.is_available():
        raise RuntimeError("This comparison requires the original Ultralytics 8.4.9 GPU validation path.")
    init_seeds(args["seed"], deterministic=args["deterministic"])
    # The training validator has batch=32 in its args but reuses a batch=64, rect=True loader.
    cfg, dataset, count = official_dataset(args, batch)
    report.update(instances=count, rectangular_batch_shapes=dataset.batch_shapes.tolist(),
                  torch_version=torch.__version__, ultralytics_version=ultralytics.__version__,
                  gpu=torch.cuda.get_device_name(0), results={})
    options.output.parent.mkdir(parents=True, exist_ok=True)
    for name, checkpoint in inputs.items():
        saved = torch.load(checkpoint, weights_only=False, map_location="cpu", mmap=True)["train_metrics"]
        loader = build_dataloader(dataset, batch=batch, workers=0, shuffle=False, rank=-1, drop_last=False)
        validator = SegmentationValidator(dataloader=loader, args=cfg, save_dir=options.output.parent)
        scores = validator(model=checkpoint)
        if validator.seen != len(lines) or not validator.args.half:
            raise RuntimeError(f"Unexpected evaluation coverage or precision: seen={validator.seen}, half={validator.args.half}")
        full = {k: float(v) for k, v in scores.items()}
        report["results"][name] = dict(standalone=full, checkpoint_train_metrics={k: float(saved[k]) for k in full if k in saved},
                                       standalone_minus_saved_mask_map=full[KEY] - float(saved[KEY]))
        print(f"{name}: saved {saved[KEY]}, standalone {full[KEY]:.12f}", flush=True)
        del loader, validator
    records = report["results"]
    report["standalone_mask_map_delta_fresh_minus_archived"] = records["fresh"]["standalone"][KEY] - records["archived"]["standalone"][KEY]
    from train_extension_student import save_json
    save_json(options.output, report)
    print(f"Saved full-precision results to {options.output}")


if __name__ == "__main__":
    main()
