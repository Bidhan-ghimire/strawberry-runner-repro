"""Cache detector boxes on the unlabeled training set, then convert prompted SAM 2 masks to YOLO polygons."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
from filelock import FileLock
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.engine.results import Masks
from ultralytics.models.sam.predict import SAM2Predictor


EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
POLYGON_POLICY = "Ultralytics Masks.xyn, all external segments merged per prompt, no holes, 8 decimals"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    staging.write_bytes(data)
    os.replace(staging, path)


def read_json(path):
    return json.loads(path.read_bytes())


def image_inventory(directory):
    items = {}
    label_names = set()
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        name = path.relative_to(directory).as_posix()
        label_name = str(Path(name).with_suffix(".txt")).casefold()
        if label_name in label_names:
            raise ValueError(f"Conflicting label paths for {name}")
        label_names.add(label_name)
        items[name] = file_digest(path)
    if not items:
        raise ValueError(f"No images in {directory}")
    return items


def detect_one(model, image, args):
    res = model.predict(image, device=args.device, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                        max_det=args.max_det, rect=args.rect, half=False, verbose=False, save=False)[0]
    if not torch.all(res.boxes.cls == 0):
        raise ValueError("Expected single-class runner detector.")
    rows = torch.cat((res.boxes.xyxy, res.boxes.conf[:, None]), dim=1).cpu().tolist()
    return {"shape": list(image.shape[:2]), "xyxy_score": rows}


def mask_lines(predictor, shape, boxes, args):
    """Decode one teacher's prompts in their original order against the current image features."""
    lines = []
    dropped = 0
    height, width = shape
    # Limit original-resolution postprocessing as well as the number of simultaneous prompts.
    step = max(1, min(args.chunk, 16_000_000 // (height * width)))
    for start in range(0, len(boxes), step):
        prompts = np.asarray(boxes[start:start + step], dtype=np.float32)[:, :4].copy()
        masks, _ = predictor.inference_features(predictor.features, (height, width),
                                               bboxes=prompts, multimask_output=False)
        if masks is None or tuple(masks.shape) != (len(prompts), height, width):
            raise RuntimeError("SAM did not return one original-resolution mask per prompt.")
        segments = Masks(masks.to("cpu", dtype=torch.uint8), (height, width)).xyn
        if len(segments) != len(prompts):
            raise RuntimeError("SAM polygon count differs from prompt count.")
        for poly in segments:
            if not np.isfinite(poly).all() or (len(poly) and (poly.min() < 0 or poly.max() > 1)):
                raise ValueError("SAM returned invalid polygon coordinates.")
            if len(poly) < 3 or cv2.contourArea(poly) <= 0:
                dropped += 1
                continue
            lines.append("0 " + " ".join(f"{v:.8f}" for v in poly.ravel()) + "\n")
        del masks
    return lines, dropped


def checked_image(path, expected_hash):
    data = path.read_bytes()
    if digest(data) != expected_hash:
        raise RuntimeError(f"Image changed during processing: {path}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def build_model(args):
    if args.step == "boxes":
        model = YOLO(str(args.weights), task="detect")
        if model.task != "detect" or len(model.names) != 1:
            raise ValueError(f"Expected a one-class detection checkpoint, found {model.task} / {model.names}.")
        return model
    predictor = SAM2Predictor(overrides={"model": str(args.weights), "device": args.device, "imgsz": args.imgsz,
                              "task": "segment", "mode": "predict", "half": False, "verbose": False, "save": False})
    predictor.setup_model(verbose=False)
    return predictor


def read_box_record(directory, index, expected, name, image_hash):
    path = directory / "records" / f"{index:06d}.json"
    contents = path.read_bytes()
    if digest(contents) != expected["sha256"]:
        raise ValueError(f"Detector cache integrity check failed for {path}")
    record = json.loads(contents)
    if record["name"] != name or record["image_sha256"] != image_hash:
        raise ValueError(f"Detector image does not match the current source: {name}")
    if len(record["xyxy_score"]) != expected["boxes"]:
        raise ValueError(f"Detector cache box count mismatch: {name}")
    return record


@dataclass
class Output:
    root: Path
    boxes: Path | None
    box_items: dict
    spec: dict
    prior: dict
    items: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)

    def read_cached(self, path, label, name, image_hash):
        if not path.is_file():
            return None
        raw = path.read_bytes()
        try:
            cached = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(cached, dict) or cached.get("name") != name or cached.get("image_sha256") != image_hash:
            return None
        if name in self.prior and digest(raw) != self.prior[name]["sha256"]:
            return None
        if self.boxes is not None and (not label.is_file() or file_digest(label) != cached.get("label_sha256")):
            return None
        return cached, raw

    def count_record(self, name, cached, raw):
        nbox = len(cached["xyxy_score"]) if self.boxes is None else cached["boxes"]
        entry = {"sha256": digest(raw), "boxes": nbox}
        self.counts.update(images=1, boxes=nbox, images_without_boxes=int(nbox == 0))
        if self.boxes is not None:
            if cached["polygons"] + cached["dropped"] != nbox:
                raise ValueError(f"Polygon count mismatch for {name}")
            for key in ("polygons", "dropped", "label_sha256"):
                entry[key] = cached[key]
            self.counts.update(polygons=cached["polygons"], dropped=cached["dropped"],
                               empty_labels=int(cached["polygons"] == 0))
        self.items[name] = entry


def prepare_output(args, out, boxes, base_spec, inputs):
    spec = base_spec.copy()
    box_items = {}
    if boxes is None:
        spec.update(conf=args.conf, iou=args.iou, max_det=args.max_det, rect=args.rect, batch=1)
    else:
        box_data = (boxes / "manifest.json").read_bytes()
        box_manifest = json.loads(box_data)
        if box_manifest["spec"]["step"] != "boxes" or box_manifest["spec"]["images_sha256"] != spec["images_sha256"]:
            raise ValueError("Detector cache and SAM must use exactly the same source images.")
        box_items = box_manifest["items"]
        if box_items.keys() != inputs.keys():
            raise ValueError("Incomplete detector manifest.")
        spec.update(box_manifest_sha256=digest(box_data), multimask_output=False, chunk=args.chunk,
                    polygon_policy=POLYGON_POLICY)

    config_path = out / "spec.json"
    if config_path.is_file():
        if read_json(config_path) != spec:
            raise ValueError(f"Settings or inputs changed in {out}. Use a distinct output directory.")
    else:
        if any(p.name not in (".writer.lock", "spec.json.tmp") for p in out.iterdir()):
            raise ValueError(f"Output folder already contains unrelated files: {out}")
        write_atomic(config_path, json_bytes(spec))
    manifest = out / "manifest.json"
    prior = read_json(manifest)["items"] if manifest.is_file() else {}
    return Output(out, boxes, box_items, spec, prior)


def run(args):
    inputs = image_inventory(args.images)
    spec = {"format_version": 1, "step": args.step, "weights_sha256": file_digest(args.weights),
            "images_sha256": digest(json_bytes(inputs)), "imgsz": args.imgsz, "dtype": "float32",
            "device": args.device, "ultralytics": ultralytics.__version__, "torch": str(torch.__version__),
            "opencv": cv2.__version__, "cuda": torch.version.cuda, "tf32": False}
    outputs = [prepare_output(args, args.out, getattr(args, "boxes", None), spec, inputs)]
    if getattr(args, "also_out", None):
        outputs.append(prepare_output(args, args.also_out, args.also_boxes, spec, inputs))
    model = None
    started = time.monotonic()
    for index, (name, image_hash) in enumerate(inputs.items()):
        pending = []
        for out in outputs:
            record = out.root / "records" / f"{index:06d}.json"
            label = (out.root / "labels" / name).with_suffix(".txt")
            existing = out.read_cached(record, label, name, image_hash)
            if existing is not None:
                out.count_record(name, *existing)
                continue
            box = (None if out.boxes is None else
                   read_box_record(out.boxes, index, out.box_items[name], name, image_hash))
            pending.append((out, record, label, box))
        if pending:
            image = checked_image(args.images / name, image_hash)
            shape = image.shape[:2]
            if any(box is not None and box["shape"] != list(shape) for _, _, _, box in pending):
                raise ValueError(f"Detector cache image dimensions differ for {name}")
            encode = any(box is not None and box["xyxy_score"] for _, _, _, box in pending)
            if model is None and (args.step == "boxes" or encode):
                model = build_model(args)
            try:
                if encode:
                    model.reset_image()
                    model.set_image(image)
                for out, record, label, box in pending:
                    if box is None:
                        cached = detect_one(model, image, args)
                    else:
                        rows = box["xyxy_score"]
                        lines, dropped = mask_lines(model, shape, rows, args)
                        data = "".join(lines).encode("ascii")
                        write_atomic(label, data)
                        cached = {"boxes": len(rows), "polygons": len(lines), "dropped": dropped,
                                  "label_sha256": digest(data)}
                    cached.update(name=name, image_sha256=image_hash)
                    raw = json_bytes(cached)
                    write_atomic(record, raw)
                    out.count_record(name, cached, raw)
            finally:
                if encode:
                    model.reset_image()
        if (index + 1) % 100 == 0 or index + 1 == len(inputs):
            for out in outputs:
                print(f"{out.root.name}: {index + 1}/{len(inputs)} images, {out.counts['boxes']} boxes, "
                      f"{time.monotonic() - started:.1f}s this invocation", flush=True)
    for out in outputs:
        write_atomic(out.root / "manifest.json", json_bytes({"spec": out.spec, "weights": str(args.weights.resolve()),
                     "counts": dict(out.counts), "items": out.items}))
        print(out.root.name, dict(out.counts), flush=True)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="step", required=True)
    detector = stages.add_parser("boxes", help="Save original-image xyxy coordinates and confidence from the detector.")
    masks = stages.add_parser("masks", help="Consume a completed box cache and produce normalized YOLO polygons.")
    for sub in (detector, masks):
        sub.add_argument("--images", type=Path, required=True)
        sub.add_argument("--weights", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--imgsz", type=int, default=320 if sub is detector else 1024)
        sub.add_argument("--device", default="0")
        sub.add_argument("--threads", type=int, default=2)
        sub.add_argument("--vram-gib", type=float, help="Optional per-process CUDA allocator cap.")
    detector.add_argument("--conf", type=float, required=True)
    detector.add_argument("--iou", type=float, default=0.7, help="Detector NMS IoU.")
    detector.add_argument("--max-det", type=int, default=300)
    detector.add_argument("--rect", action=argparse.BooleanOptionalAction, default=False)
    masks.add_argument("--boxes", type=Path, required=True)
    masks.add_argument("--also-boxes", type=Path, help="Optional second teacher cache on the identical image set.")
    masks.add_argument("--also-out", type=Path, help="Separate label directory for the second teacher.")
    masks.add_argument("--chunk", type=int, default=2, help="Upper bound on simultaneous box prompts.")
    args = cli.parse_args()
    if args.imgsz < 1 or args.threads < 1 or (args.vram_gib is not None and args.vram_gib <= 0):
        cli.error("Image size, thread count and optional memory cap must be positive.")
    if args.step == "masks" and args.chunk < 1:
        cli.error("Chunk size must be positive.")
    if args.step == "masks":
        if (args.also_boxes is None) != (args.also_out is None):
            cli.error("Supply --also-boxes and --also-out together.")
        if args.also_out is not None and args.also_out.resolve() == args.out.resolve():
            cli.error("The two label outputs must be different directories.")
    if args.step == "boxes" and (not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1 or args.max_det < 1):
        cli.error("Detector thresholds must be in [0,1] and max-det must be positive.")
    return args


@torch.inference_mode()
def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.vram_gib is not None and args.device != "cpu":
        device = int(args.device.removeprefix("cuda:"))
        capacity = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1, args.vram_gib * 2**30 / capacity), device)
    outputs = [args.out]
    if getattr(args, "also_out", None):
        outputs.append(args.also_out)
    with ExitStack() as locks:
        for out in sorted(outputs):
            out.mkdir(parents=True, exist_ok=True)
            locks.enter_context(FileLock(str(out / ".writer.lock"), timeout=0))
        run(args)


if __name__ == "__main__":
    main()
