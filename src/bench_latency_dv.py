"""Benchmark batch-one DroneVehicle prediction on decoded IR frames, including pre/postprocessing."""

import argparse
import csv
import json
import math
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from configs.experiments import PRESETS
from src.train_runner import _file_sha256

DEFAULT_MODELS = [
    "dv_ir_yolo26n", "dv_kd_track_a_s", "dv_kd_track_b_v2_s", "dv_ir_teacher_s",
    "dv_sota_yolov8n", "dv_sota_yolov10n", "dv_sota_yolo11n", "dv_sota_yolo12n",
]
FIELDS = ("exp_name", "backend", "device", "shape_hw", "source", "unique_images",
          "params_m", "weights_sha256_16", "is_e2e_model", "mean_ms", "std_ms",
          "p50_ms", "p95_ms", "p99_ms", "max_ms", "fps")


def latency_stats(samples):
    """Population standard deviation and linearly interpolated percentiles in milliseconds."""
    values = sorted(samples)
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Expected positive finite latency samples")

    def percentile(q):
        pos = (len(values) - 1) * q
        lo = math.floor(pos)
        return values[lo] + (values[math.ceil(pos)] - values[lo]) * (pos - lo)

    mean = statistics.fmean(values)
    return dict(mean_ms=mean, std_ms=statistics.pstdev(values), p50_ms=percentile(.50),
                p95_ms=percentile(.95), p99_ms=percentile(.99), max_ms=values[-1], fps=1000 / mean)


def sample_images(dataset_root, count=100):
    """Sample evenly across annotation-count ranks, including both density extremes."""
    if count < 1:
        raise ValueError("count must be positive")
    dataset = dataset_root / "dronevehicle_ir"
    images = dataset / "images" / "test"
    labels = dataset / "labels" / "test"

    def density(path):
        label = (labels / path.relative_to(images)).with_suffix(".txt")
        if not label.is_file():
            return 0
        return sum(bool(line.strip()) for line in label.read_text().splitlines())

    paths = sorted(p for p in images.rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
                   and p.is_file())
    paths.sort(key=density)
    if len(paths) > count:
        paths = [paths[round(i * (len(paths) - 1) / max(1, count - 1))] for i in range(count)]
    random.Random(42).shuffle(paths)
    return paths


def checkpoints(names, drive_dir, work_dir):
    for name in names:
        for root in (drive_dir, work_dir):
            if root is not None:
                path = root / "runs" / name / "weights" / "best.pt"
                if path.is_file():
                    yield name, path
                    break
        else:
            print(f"WARNING: skipping {name}: runs/{name}/weights/best.pt missing from "
                  f"Drive ({drive_dir}) and work directory ({work_dir})", file=sys.stderr)


def is_e2e_model(name, model):
    if name in PRESETS:
        return PRESETS[name].is_e2e_model
    head = model.model.model[-1]
    return bool(getattr(head, "end2end", False))


def load_images(paths):
    import numpy as np

    if not paths:
        print("WARNING: no DroneVehicle test IR images found, using synthetic input", file=sys.stderr)
        gray = np.random.default_rng(42).integers(0, 256, (512, 640, 1), dtype=np.uint8)
        return [gray.repeat(3, axis=2)]
    import cv2

    frames = []
    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode test IR image {path}")
        frames.append(frame)
    return frames


def benchmark_predict(model, frames, shape, device, synchronize=None):
    samples = []
    for i in range(-20, 100):
        frame = frames[i % len(frames)]
        if synchronize:
            synchronize()
        start = time.perf_counter_ns()
        model.predict(frame, imgsz=shape, device=device, batch=1, rect=False, verbose=False)
        if synchronize:
            synchronize()
        if i >= 0:
            samples.append((time.perf_counter_ns() - start) / 1e6)
    return latency_stats(samples)


def export_static(weights, directory, shape):
    from ultralytics import YOLO

    directory.mkdir(parents=True, exist_ok=True)
    # The exporter writes beside its checkpoint. Stage a copy away from the training run.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / "best.pt"
        shutil.copyfile(weights, staged)
        path = YOLO(str(staged)).export(format="onnx", imgsz=shape, batch=1, dynamic=False,
                                        device="cpu", simplify=False, nms=False)
        return Path(path).replace(directory / f"best_{shape[0]}x{shape[1]}.onnx")


def run_benchmarks(found, args):
    import torch
    from ultralytics import YOLO

    paths = sample_images(args.dataset_root)
    frames = load_images(paths)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sync = torch.cuda.synchronize if device != "cpu" else None
    for name, weights in found:
        model = YOLO(str(weights))
        metadata = dict(exp_name=name, params_m=sum(p.numel() for p in model.model.parameters()) / 1e6,
                        weights_sha256_16=_file_sha256(weights)[:16], is_e2e_model=is_e2e_model(name, model),
                        source="test_ir" if paths else "synthetic", unique_images=len(frames))
        for shape in ((640, 640), (512, 640)):
            metadata["shape_hw"] = f"{shape[0]}x{shape[1]}"
            stats = benchmark_predict(model, frames, shape, device, sync)
            yield dict(metadata, backend="pytorch", device=device, **stats)
            if args.export_onnx:
                try:
                    import onnxruntime  # noqa: F401 - check before loading the Ultralytics ORT backend

                    path = export_static(weights, args.work_dir / "onnx_bench" / name, shape)
                    predictor = YOLO(str(path), task="detect")
                    stats = benchmark_predict(predictor, frames, shape, "cpu")
                except Exception as exc:
                    print(f"WARNING: skipping ONNX benchmark for {name} {shape}: {exc}", file=sys.stderr)
                    continue
                yield dict(metadata, backend="onnxruntime", device="cpu", **stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/work"))
    parser.add_argument("--drive-dir", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path("/content/datasets"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--export-onnx", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    found = list(checkpoints(args.models, args.drive_dir, args.work_dir))
    rows = list(run_benchmarks(found, args)) if found else []
    directory = (args.drive_dir or args.work_dir) / "results"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "dv_latency_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (directory / "dv_latency_benchmark.json").write_text(json.dumps(rows, indent=2) + "\n")

    print("| " + " | ".join(FIELDS) + " |")
    print("| " + " | ".join("---" for _ in FIELDS) + " |")
    for row in rows:
        print("| " + " | ".join(str(row[k]) if not isinstance(row[k], float) or k == "params_m"
                                else f"{row[k]:.3f}" for k in FIELDS) + " |")


if __name__ == "__main__":
    main()
