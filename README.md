# Zero-Latency Distillation for NMS-Free, DFL-Free Infrared UAV Detection

Official code, experiment presets, unit tests, and archived evaluation metrics for:

> **Zero-Latency Distillation for NMS-Free, DFL-Free Infrared UAV Detection: Overcoming Gradient Isolation and Day–Night Cross-Modal Shift**  
> Xiaoyu He — Chengdu Neusoft University (`hexiaoyu@nsu.edu.cn`, ORCID: `0009-0005-0467-658X`)  
> *Submitted to Infrared Physics & Technology (Elsevier)*

---

## Overview

End-to-end, NMS-free and DFL-free detectors such as **YOLO26n** (`2.54 M` params, `6.04 GFLOPs`) simplify thermal infrared (IR) UAV deployment, yet suffer from a native accuracy inversion on DroneVehicle (`78.13%` mAP50 vs. `78.61%` for YOLO12n) and a `+0.93 pp` gap ($\Delta_{\mathrm{E2E}}$) between auxiliary O2M and deployed O2O heads.

This repository implements a **zero-added-architecture** (`+0` parameters, `+0` FLOPs at inference) two-track distillation framework tailored to YOLO26:

* **Track A (Pure-IR Single-Modal Distillation)**:
  * **M1 (F-PKD)**: STAL-floored foreground-focused channel Pearson correlation distillation.
  * **M2 (CrossKD-O2O)**: Differentiable gradient bridge routing un-detached adapted student neck features through the frozen teacher O2O head to bypass `x_detach`.
  * **M3 (QG-Head)**: Exact same-object intersection quality-gated DFL-free head calibration (CIoU + GT-normalized 4-edge Smooth-$L_1$ + unclamped binary KL).
* **Track B v2 (Night-Safe Privileged Cross-Modal Distillation, $\text{RGB}+\text{IR}\!\to\!\text{IR-only}$)**:
  * Valid-pixel `quantile_macro` illumination circuit breaker, per-anchor dual-teacher advantage gate, $3\times 3$ low-pass structural pooling, strict prohibition of RGB box regression KD, and foreground-proportional normalization.
  * All teachers and external $1\times 1$ adapters reside outside the student and EMA graphs and are stripped at export, preserving the unmodified 708-tensor YOLO26n checkpoint.

---

## Key Results on DroneVehicle (8,980 Test IR Images)

All distilled models keep the exact unmodified YOLO26n inference topology (`2.54 M` / `6.04 GFLOPs`).

| Model | Mode | Test mAP50 (%) | Test mAP50-95 (%) | Day mAP50 (%) | Night mAP50 (%) | $\Delta_{\mathrm{E2E}}$ (pp) | ONNX CPU $512\times 640$ Mean / P95 (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26s (IR Teacher, training only) | E2E | 79.94 | 59.63 | 78.58 | 81.48 | +0.71 | 44.03 / 47.76 | 22.7 |
| YOLOv8n | NMS | 77.60 | 57.48 | 75.66 | 79.76 | — | 30.39 / 33.97 | 32.9 |
| YOLOv10n | E2E | 78.51 | 58.08 | 76.74 | 80.64 | +0.66 | 28.90 / 31.66 | 34.6 |
| YOLO11n | NMS | 78.53 | 58.33 | 76.61 | 80.95 | — | 29.53 / 33.43 | 33.9 |
| YOLO12n | NMS | 78.61 | 58.45 | 77.12 | 80.66 | — | 35.83 / 42.79 | 27.9 |
| YOLO26n (Base) | E2E | 78.13 | 57.66 | 76.12 | 80.55 | +0.93 | 19.59 / 20.22 | 51.1 |
| + CWD | E2E | 78.36 | 57.97 | 76.46 | 80.53 | +0.87 | — | — |
| + Conf-$L_2$ | E2E | 78.55 | 58.08 | 76.67 | 80.76 | +0.80 | — | — |
| **Ours Track A (IR→IR)** | E2E | 79.13 | **58.63** | 77.07 | 81.42 | +0.58 | 20.15 / 21.42 | 49.6 |
| **Ours Track B v2 (RGB+IR→IR)** | E2E | **79.18** | 58.50 | **77.25** | **81.52** | **+0.48** | **20.09 / 21.28** | **49.8** |

Archived CSV/JSON evaluation logs for both DroneVehicle and HIT-UAV are included under `results/`.

---

## Repository Structure

```text
ir-yolo26-paper/
├── configs/
│   ├── experiments.py                 # Experiment presets (DroneVehicle & HIT-UAV baselines, Track A, Track B v1/v2, ablations)
│   └── models/yolo26n_p2p4.yaml       # Exploratory architecture config
├── src/
│   ├── modules/
│   │   ├── kd_yolo26.py               # Core Track A (F-PKD, CrossKD-O2O, QG-Head) & Track B v2 implementation
│   │   ├── paired_rgbt_data.py        # Synchronized IR+RGB augmentation and valid-pixel mask pipeline
│   │   └── hooks.py                   # Training-time hooks and adapter lifecycle management
│   ├── train_runner.py                # Unified training CLI (MuSGD/AdamW adapter-safe stepping, checkpointing)
│   ├── eval_utils.py                  # Full/Day/Night/Rect evaluation & Δ_E2E computation
│   ├── bench_latency_dv.py            # Unified batch-1 L4 GPU & static ONNXRuntime CPU latency benchmark
│   ├── prepare_dronevehicle.py        # DroneVehicle border removal & HBB label conversion
│   └── prepare_hituav.py              # HIT-UAV dataset preparation
├── results/
│   ├── master_results_dronevehicle.csv
│   ├── master_results_hituav.csv
│   ├── dv_latency_benchmark.csv
│   └── dv_latency_benchmark.json
├── tests/
│   ├── test_track_b_v2.py             # Unit tests for quantile_macro circuit breaker & normalization
│   ├── test_exported_student_purity.py# Verifies 708-tensor / 0-hook native YOLO26n export purity
│   └── test_dronevehicle_noborder.py  # Border-removal geometry verification
└── requirements.txt
```

---

## Quick Start

### 1. Environment Setup
Tested with Python 3.10+, PyTorch `2.14.1+cu130`, and Ultralytics `8.4.219`:

```bash
pip install -r requirements.txt
```

### 2. List All Experiment Presets
```bash
python3 -m src.train_runner --list
```

### 3. Run Verification Unit Tests
```bash
pytest tests/
```

### 4. Datasets
* **DroneVehicle**: Publicly available from Sun et al. (IEEE TCSVT 2022). Prepare border-free HBB annotations using `src/prepare_dronevehicle.py`.
* **HIT-UAV**: Publicly available from Suo et al. (Scientific Data 2023). Prepare using `src/prepare_hituav.py`.

---

## Citation

If you find this code or benchmark useful, please cite the accompanying manuscript upon publication.
