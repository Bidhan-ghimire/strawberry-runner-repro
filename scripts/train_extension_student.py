"""Train an original YOLO11x-seg student with its saved settings, optionally auditing a short probe."""

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extension_large"
ORIGINAL = Path("C:/from external drive/Strawberry Runner Model weights/segment")
RUN_NAMES = (
    "sam_run1_yolo11x_seg_L20_seed42",
    "run2_student_yolo11x_seg_L20_plus_pseudoU_seed42",
    "run3_student_yolo11x_seg_L20_plus_oraclePseudoU_seed42",
)


def hash_tensors(values):
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        if not torch.is_tensor(value):
            continue
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        raw = value.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(raw.numpy()))
    return digest.hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def training_args(run, name, study_root=EXT):
    import torch
    import ultralytics

    if run in (1, 2):
        recipe = "human_student" if run == 1 else "pseudo_student"
        source = ROOT / "configs/runner_budgets" / f"{recipe}.json"
        checkpoint = json.loads(source.read_bytes())
    else:
        source = ORIGINAL / RUN_NAMES[run - 1] / "weights" / "best.pt"
        checkpoint = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if checkpoint["version"] != ultralytics.__version__:
        raise ValueError(f"Original Ultralytics version {checkpoint['version']}, installed {ultralytics.__version__}")
    args = dict(checkpoint["train_args"])
    required = dict(epochs=1000, patience=20, nbs=64, batch=32, workers=8, seed=42,
                    model="yolo11x-seg.pt", optimizer="auto", resume=False)
    if any(args.get(key) != value for key, value in required.items()):
        raise ValueError(f"Unexpected training recipe in {source}")
    initialization = ROOT / "weights" / "yolo11x-seg.pt"
    study_root = study_root.resolve()
    dataset = study_root / "datasets" / f"run{run}" / "data.yaml"
    for project_input in (initialization, dataset):
        if not project_input.is_file():
            raise FileNotFoundError(project_input)
    args.update(model=str(initialization), data=str(dataset),
                device=0, project=str(study_root / "training"), name=name, exist_ok=False)
    return args, source


class Audit:
    def __init__(self, path, options, args, source):
        self.path = path
        self.probe = options.probe_epochs
        self.data = dict(options=vars(options), recipe_source=str(source), train_args=args,
                         epochs=[], status="starting", notes="Epoch 1 includes warmup. Times include enabled instrumentation.")
        self.current = None
        self.previous_train_end = None
        self.steps = 0
        self.fit_end_seen = False
        self.write()

    def write(self):
        save_json(self.path, self.data)

    def clock(self, trainer):
        import torch
        if trainer.device.type == "cuda":
            torch.cuda.synchronize(trainer.device)
        return perf_counter()

    def train_start(self, trainer):
        self.data.update(status="training", optimizer=type(trainer.optimizer).__name__,
                         optimizer_requested=trainer.args.optimizer,
                         optimizer_groups=[{k: group[k] for k in ("initial_lr", "lr", "momentum", "betas", "weight_decay")
                                            if k in group} for group in trainer.optimizer.param_groups],
                         train_workers=trainer.train_loader.num_workers,
                         validation_workers=trainer.test_loader.num_workers,
                         train_batches=len(trainer.train_loader))
        def step_done(*_):
            self.steps += 1
        trainer.optimizer.register_step_post_hook(step_done)
        if self.probe:
            self.data["initial_weight_sha256"] = hash_tensors(trainer.model.state_dict())
        self.write()

    def epoch_start(self, trainer):
        import psutil
        import torch
        self.fit_end_seen = False
        self.start = self.clock(trainer)
        self.last_batch_end = self.start
        self.current = dict(epoch=trainer.epoch + 1, warmup_epoch=trainer.epoch == 0,
                            train_loader_wait_s=0., validation_s=0., save_s=0.,
                            between_train_epochs_s=None if self.previous_train_end is None
                            else self.start - self.previous_train_end)
        self.data["epochs"].append(self.current)
        self.current["min_host_available_gib"] = psutil.virtual_memory().available / 2**30
        if self.probe:
            self.current["batches"] = []
        if trainer.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.device)

    def batch_start(self, trainer):
        self.current["train_loader_wait_s"] += perf_counter() - self.last_batch_end
        self.before_steps = self.steps

    def input_batch(self, batch):
        if self.probe:
            self.batch = dict(input_sha256=hash_tensors(batch),
                              image_names=[Path(f).name for f in batch["im_file"]])

    def batch_end(self, trainer):
        import psutil
        self.current["min_host_available_gib"] = min(
            self.current["min_host_available_gib"], psutil.virtual_memory().available / 2**30
        )
        if self.probe:
            self.batch.update(loss=float(trainer.loss.detach()),
                              losses=trainer.loss_items.detach().cpu().tolist(),
                              lr=[float(g["lr"]) for g in trainer.optimizer.param_groups],
                              accumulate=int(trainer.accumulate),
                              optimizer_steps=self.steps - self.before_steps,
                              optimizer_steps_total=self.steps)
            self.current["batches"].append(self.batch)
        self.last_batch_end = perf_counter()

    def epoch_train_end(self, trainer):
        self.previous_train_end = self.clock(trainer)
        self.current["train_s"] = self.previous_train_end - self.start
        self.current["optimizer_steps_total"] = self.steps

    def fit_end(self, trainer):
        import torch
        # Ultralytics also calls this after its separate final validation of best.pt.
        if self.fit_end_seen:
            return
        self.fit_end_seen = True
        elapsed = self.clock(trainer) - self.start
        self.current.update(epoch_wall_s=elapsed, metrics={k: float(v) for k, v in trainer.metrics.items()})
        if trainer.device.type == "cuda":
            self.current.update(peak_allocated_gib=torch.cuda.max_memory_allocated(trainer.device) / 2**30,
                                peak_reserved_gib=torch.cuda.max_memory_reserved(trainer.device) / 2**30)
        if self.probe:
            self.current["weight_sha256"] = hash_tensors(trainer.model.state_dict())
            if trainer.epoch + 1 >= self.probe:
                # Stop only after the normal update, validation and save. Keep the 1000-epoch
                # horizon for optimizer selection, LR scheduling, mosaic and warmup.
                trainer.stop = True
                torch.save({k: v.detach().cpu() for k, v in trainer.model.state_dict().items()},
                           self.path.parent / "probe_final_weights.pt")
        self.write()

    def timed(self, trainer, key, operation):
        start = self.clock(trainer)
        try:
            return operation()
        finally:
            self.current[key] += self.clock(trainer) - start


def make_trainer(audit, options):
    import torch
    from ultralytics.data import build_dataloader
    from ultralytics.models.yolo.segment import SegmentationTrainer
    from ultralytics.models.yolo.detect import DetectionTrainer

    trainer_type = DetectionTrainer if getattr(options, "teacher", False) else SegmentationTrainer

    class StudentTrainer(trainer_type):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "train" and options.logical_workers:
                from logical_workers import build_logical_loader
                if self.args.rect or self.args.compile or self.args.workers != options.logical_workers:
                    raise ValueError("This probe expects the original shuffled, uncompiled eight-worker recipe.")
                dataset = self.build_dataset(dataset_path, mode, batch_size)
                return build_logical_loader(dataset, batch_size, options.logical_workers, rank)
            if mode != "val" or options.validation_workers is None:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            # Single GPU, same validation dataset, batch, order and generator as 8.4.9.
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            return build_dataloader(dataset, batch=batch_size, workers=options.validation_workers,
                                    shuffle=False, rank=rank, drop_last=False)

        def preprocess_batch(self, batch):
            audit.input_batch(batch)
            return super().preprocess_batch(batch)

        def validate(self):
            return audit.timed(self, "validation_s", super().validate)

        def save_model(self):
            return audit.timed(self, "save_s", super().save_model)

        def _do_train(self):
            offload = torch.autograd.graph.save_on_cpu(pin_memory=False) if options.save_on_cpu else nullcontext()
            activations = nullcontext()
            if options.checkpoint_activations:
                from activation_memory import checkpoint_activations
                activations = checkpoint_activations(lambda: self.model)
            with offload, activations:
                return super()._do_train()

    return StudentTrainer


def compare_probes(reference_path, current):
    import torch

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    original = [b for epoch in reference["epochs"] for b in epoch["batches"]]
    trial = [b for epoch in current.data["epochs"] for b in epoch["batches"]]
    if not trial or len(original) != len(trial):
        raise ValueError("Probe batch counts differ or there are no completed batches.")
    equality = {k: all(a[k] == b[k] for a, b in zip(original, trial))
                for k in ("input_sha256", "image_names", "lr", "accumulate", "optimizer_steps")}
    maximum_loss = max(abs(x - y) for a, b in zip(original, trial)
                       for x, y in zip([a["loss"], *a["losses"]], [b["loss"], *b["losses"]], strict=True))
    previous = torch.load(reference_path.parent / "probe_final_weights.pt", map_location="cpu", mmap=True,
                          weights_only=True)
    latest = torch.load(current.path.parent / "probe_final_weights.pt", map_location="cpu", mmap=True,
                        weights_only=True)
    if previous.keys() != latest.keys():
        raise ValueError("Probe model state keys differ.")
    max_weight = 0.
    for key, value in latest.items():
        if value.numel() and not torch.equal(value, previous[key]):
            max_weight = max(max_weight, float((value.double() - previous[key].double()).abs().max()))
    return dict(reference=str(reference_path), matched_batch_fields=equality,
                initial_weights_identical=reference["initial_weight_sha256"] == current.data["initial_weight_sha256"],
                max_abs_batch_loss_delta=maximum_loss, max_abs_final_state_delta=max_weight,
                epoch_weights_identical=[a["weight_sha256"] == b["weight_sha256"]
                                         for a, b in zip(reference["epochs"], current.data["epochs"], strict=True)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--study-root", type=Path, default=EXT,
                        help="Study with datasets/runN/data.yaml inputs and a training/ output directory.")
    parser.add_argument("--name", required=True, help="New directory name within the study's training/ directory.")
    parser.add_argument("--seed", type=int, help="Override the archived seed for a paired repeat.")
    parser.add_argument("--teacher", action="store_true", help="Train the detector on teacher/dataset/data.yaml.")
    parser.add_argument("--sgd", action="store_true", help="Use momentum SGD at every label budget.")
    parser.add_argument("--probe-epochs", type=int, help="Stop after this many normal training epochs.")
    parser.add_argument("--reference-audit", type=Path, help="Completed, equally long probe audit.json to compare.")
    parser.add_argument("--vram-gib", type=float, help="Cap PyTorch's CUDA caching allocator in GiB.")
    parser.add_argument("--save-on-cpu", action="store_true", help="Offload autograd saved tensors to host memory.")
    parser.add_argument("--checkpoint-activations", action="store_true",
                        help="Recompute selected model blocks during backward to reduce saved activation memory.")
    parser.add_argument("--validation-workers", type=int, choices=(0, 1),
                        help="Limit validation subprocesses on Windows. Original default is 16. Training stays at 8.")
    parser.add_argument("--logical-workers", nargs="?", const=8, type=int, choices=(8,),
                        help="Experimental: emulate the original 8 training workers in 1 process. "
                             "Check against an identically configured native probe using --reference-audit.")
    options = parser.parse_args()
    if not options.name or Path(options.name).name != options.name or options.name in (".", ".."):
        parser.error("--name must be a single new directory name")
    if options.reference_audit and not options.probe_epochs:
        parser.error("--reference-audit needs --probe-epochs")
    if options.probe_epochs is not None and not 1 <= options.probe_epochs <= 1000:
        parser.error("--probe-epochs must be between 1 and 1000")
    import torch
    from ultralytics import YOLO

    if options.teacher:
        from stratified_teacher import INITIAL, INITIAL_SHA256
        from stage_extension import file_hash
        import ultralytics
        if options.run != 2 or file_hash(INITIAL).hex() != INITIAL_SHA256:
            raise ValueError("Expected the reduced-label detector and its pinned initialization.")
        source = ROOT / "configs/runner_budgets/detector.json"
        archived = json.loads(source.read_bytes())
        if archived["version"] != ultralytics.__version__:
            raise ValueError("Installed detector trainer differs from archived recipe version")
        args = dict(archived["train_args"])
        del archived
        args.update(model=str(INITIAL), data=str(options.study_root / "teacher/dataset/data.yaml"),
                    project=str(options.study_root / "training"), name=options.name, device=0, resume=False)
    else:
        args, source = training_args(options.run, options.name, options.study_root)
    if options.seed is not None:
        args["seed"] = options.seed
    if options.sgd:
        # The study reports lr=0.01 with momentum SGD. The study-era Ultralytics
        # auto-SGD branch used momentum 0.9 and zero initial bias LR during warmup.
        args.update(optimizer="SGD", lr0=0.01, momentum=0.9, warmup_bias_lr=0.0)
    if not torch.cuda.is_available():
        raise RuntimeError("The student recipe requires a CUDA device.")
    if options.vram_gib is not None:
        device_bytes = torch.cuda.get_device_properties(0).total_memory
        fraction = options.vram_gib * 2**30 / device_bytes
        if not 0 < fraction <= 1:
            parser.error("--vram-gib must be positive and fit within device memory")
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    directory = Path(args["project"]) / options.name
    directory.mkdir(parents=True, exist_ok=False)
    # Reserve this exact directory before training, including a readout on early failure.
    args["exist_ok"] = True
    audit = Audit(directory / "audit.json", options, args, source)
    try:
        model = YOLO(args["model"])
        for name, callback in (("on_train_start", audit.train_start), ("on_train_epoch_start", audit.epoch_start),
                               ("on_train_batch_start", audit.batch_start), ("on_train_batch_end", audit.batch_end),
                               ("on_train_epoch_end", audit.epoch_train_end), ("on_fit_epoch_end", audit.fit_end)):
            model.add_callback(name, callback)
        started = perf_counter()
        model.train(trainer=make_trainer(audit, options), **args)
        audit.data["train_call_wall_s"] = perf_counter() - started
        if options.reference_audit:
            audit.data["comparison"] = compare_probes(options.reference_audit, audit)
        audit.data["status"] = "completed"
    except BaseException as exc:
        audit.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        audit.write()


if __name__ == "__main__":
    main()
