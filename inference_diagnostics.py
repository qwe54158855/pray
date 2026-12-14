"""Analyze saved predictions and test fixed fusion checkpoints under degradation."""

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import sys

import cv2
import numpy as np
import torch

from audit_evidence import CONTRASTS, DATASETS, METRICS, load_results
from compare_cddfuse import fuse, score_image
from train_fusion import FusionModel, paired_paths


def bootstrap(root, output):
    sources = (
        root / "runs/cddfuse-scratch/seed29/ablation/results",
        root / "runs/cddfuse-scratch/seed41-validation/results",
    )
    data = {}
    for directory in sources:
        data.update(load_results(directory))
    with (output / "image-bootstrap.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "contrast", "metric", "images", "mean_change",
                         "percentile_2.5", "percentile_97.5", "resamples", "resampling_unit"))
        for dataset in DATASETS:
            for name, models, weights in CONTRASTS:
                if any((dataset, model) not in data for model in models):
                    continue
                scores = [data[dataset, model] for model in models]
                ids = sorted(scores[0])
                assert all(set(ids) == rows.keys() for rows in scores)
                differences = np.asarray([
                    [sum(w * rows[key][i] for w, rows in zip(weights, scores))
                     for i in range(len(METRICS))] for key in ids
                ])
                rng = np.random.default_rng(20261212)
                sampled = differences[rng.integers(0, len(ids), (5000, len(ids)))].mean(axis=1)
                lower, upper = np.quantile(sampled, (.025, .975), axis=0)
                for i, metric in enumerate(METRICS):
                    writer.writerow((dataset, name, metric, len(ids), differences[:, i].mean(),
                                     lower[i], upper[i], 5000, "paired images, fixed trained models"))
    print("IMAGE_BOOTSTRAP_COMPLETE", flush=True)


def degrade_pair(ir, vis, condition, index):
    infrared, visible = ir.copy(), vis.copy()
    generator = np.random.default_rng(20261212 + index)
    if condition.startswith(("noise_", "hetero_", "gamma2_noise_", "both_noise_")):
        sigma = float(condition.split("_")[-1])
        noise = generator.normal(0, sigma * 255, vis.shape).astype(np.float32)
        if condition.startswith("hetero_"):
            noise *= 1 - 0.6 * vis / 255
        if condition.startswith("gamma2_"):
            visible = 255 * (vis / 255) ** 2
        visible = np.clip(visible + noise, 0, 255)
    if condition.startswith(("ir_noise_", "both_noise_")):
        sigma = float(condition.split("_")[-1])
        noise = generator.normal(0, sigma * 255, ir.shape).astype(np.float32)
        infrared = np.clip(ir + noise, 0, 255)
    if condition.startswith("blur_sigma"):
        sigma = float(condition.removeprefix("blur_sigma"))
        visible = cv2.GaussianBlur(vis, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                  borderType=cv2.BORDER_REFLECT_101)
    if condition == "gamma2":
        visible = 255 * (vis / 255) ** 2
    if condition.startswith("shift_"):
        pixels = int(condition.split("_")[-1])
        matrix = np.float32([[1, 0, pixels], [0, 1, 0]])
        infrared = cv2.warpAffine(ir, matrix, (ir.shape[1], ir.shape[0]),
                                 flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    return infrared, visible


def robustness(root, output, extended=False, reuse=None, selected_variants=None):
    upstream = root / "code/MMIF-CDDFuse-main"
    sys.path.insert(0, str(upstream))
    from utils.Evaluator import Evaluator, image_read_cv2

    ir_paths, vis_paths = paired_paths(root / "datasets/MSRS/test")
    rng = random.Random(20261212)
    ids = []
    for suffix in ("D", "N"):
        candidates = sorted(key for key in ir_paths if key.endswith(suffix))
        ids.extend(rng.sample(candidates, 15))
    ids.sort()
    variants = ("baseline", "base_context", "two_path")
    conditions = ("clean", "noise_0.01", "noise_0.03", "blur_sigma1")
    if extended:
        variants = ("baseline", "simplegate_freq_cbam", "base_context",
                    "band_detail", "two_path_shared_gate", "two_path")
        conditions = (
            "clean", "noise_0.01", "noise_0.012", "noise_0.025", "noise_0.03",
            "noise_0.05", "noise_0.10", "hetero_0.012", "hetero_0.025", "hetero_0.05",
            "blur_sigma1", "blur_sigma2", "gamma2", "gamma2_noise_0.025",
            "ir_noise_0.025", "both_noise_0.025", "shift_1", "shift_2",
        )
    if selected_variants is not None:
        if not set(selected_variants) <= set(variants):
            raise ValueError("Requested model is outside this diagnostic protocol")
        variants = tuple(selected_variants)
    protocol = {
        "seed": 29, "epoch": 120, "images": ids, "day": 15, "night": 15,
        "selection": "seeded random sample without metric-based selection",
        "conditions": conditions,
        "variants": variants,
        "degradation": "visible only unless ir_noise, both_noise, or infrared horizontal shift",
        "noise": "additive independent Gaussian, sigma relative to [0,1], clipped to [0,255]",
        "hetero": "visible Gaussian noise multiplied by (1 - 0.6 * clean visible / 255)",
        "blur": "OpenCV GaussianBlur, automatic kernel, reflect-101 border",
        "gamma2": "visible darkening by power 2 in [0,1], a synthetic exposure diagnostic",
        "shift": "infrared shifted horizontally by 1 or 2 pixels, nearest + replicate border",
        "targets": "clean original infrared and visible source images for all conditions",
        "scope": "30-image balanced diagnostic subset, fixed Seed 29 checkpoints",
        "checkpoints": {},
    }
    for variant in variants:
        path = root / "runs/cddfuse-scratch/seed29" / variant / "latest.pth"
        protocol["checkpoints"][variant] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "robustness-protocol.json").write_text(json.dumps(protocol, indent=2))
    fields = ("model", "condition", "image", *METRICS)
    values = {}
    cached = {}
    sources = [output / "robustness-per-image.csv"]
    for source in reuse or []:
        sources.append(source / "robustness-per-image.csv")
        previous = json.loads((source / "robustness-protocol.json").read_text())
        assert previous["images"] == ids and previous["seed"] == 29 and previous["epoch"] == 120
        for variant, checksum in previous["checkpoints"].items():
            if variant in variants:
                assert protocol["checkpoints"][variant] == checksum
    for source in sources:
        if source.is_file():
            with source.open(newline="") as file:
                for row in csv.DictReader(file):
                    key = row["model"], row["condition"], row["image"]
                    scores = tuple(float(row[metric]) for metric in METRICS)
                    if key in cached and cached[key] != scores:
                        raise ValueError(f"Conflicting cached diagnostic result {key}")
                    cached[key] = scores
    with (output / "robustness-per-image.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for variant in variants:
            path = root / "runs/cddfuse-scratch/seed29" / variant / "latest.pth"
            state = torch.load(path, map_location="cpu", weights_only=True)
            assert (state["epoch"], state["seed"], state["stage"]) == (120, 29, variant)
            model = FusionModel(upstream, variant, None)
            model.load_state_dict(state["model"])
            model.cuda().eval()
            for condition in conditions:
                rows = []
                for index, key in enumerate(ids):
                    cache_key = variant, condition, key
                    if cache_key in cached:
                        row = cached[cache_key]
                        rows.append(row)
                        writer.writerow((variant, condition, key, *row))
                        file.flush()
                        continue
                    ir = image_read_cv2(str(ir_paths[key]), "GRAY")
                    vis = image_read_cv2(str(vis_paths[key]), "GRAY")
                    degraded_ir, degraded_vis = degrade_pair(ir, vis, condition, index)
                    fused = np.clip(fuse(model, degraded_ir, degraded_vis, "cuda"), 0, 255).astype(np.uint8)
                    scores = score_image(Evaluator, ir, vis, fused.astype(np.float32))
                    mapped = dict(zip(
                        ("EN", "SD", "SF", "MI", "SCD", "VIF", "Qabf", "SSIM_legacy", "SSIM_255"),
                        scores,
                    ))
                    row = tuple(mapped[metric] for metric in METRICS)
                    rows.append(row)
                    writer.writerow((variant, condition, key, *row))
                    file.flush()
                values[variant, condition] = [mean(column) for column in zip(*rows)]
                print(variant, condition, dict(zip(METRICS, values[variant, condition])), flush=True)
            del model, state
            gc.collect()
            torch.cuda.empty_cache()
    with (output / "robustness-summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "condition", "images", *METRICS))
        for (variant, condition), row in values.items():
            writer.writerow((variant, condition, len(ids), *row))
    with (output / "robustness-per-image.csv").open(newline="") as file:
        per_image = {(row["model"], row["condition"], row["image"]): row
                     for row in csv.DictReader(file)}
    with (output / "robustness-paired.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "comparison", "condition", "subset", "metric", "images",
                         "mean_change", "higher", "lower"))
        for variant in variants:
            for condition in conditions:
                comparisons = [(other, condition) for other in
                               ("baseline", "base_context", "two_path_shared_gate")
                               if other in variants and other != variant]
                if condition != "clean":
                    comparisons.append((variant, "clean"))
                for comparator, reference in comparisons:
                    for subset, selected in (
                        ("all", ids), ("day", [key for key in ids if key.endswith("D")]),
                        ("night", [key for key in ids if key.endswith("N")]),
                    ):
                        for metric in METRICS:
                            changes = [
                                float(per_image[variant, condition, key][metric])
                                - float(per_image[comparator, reference, key][metric])
                                for key in selected
                            ]
                            writer.writerow((variant, f"{comparator}/{reference}", condition,
                                             subset, metric, len(selected), mean(changes),
                                             sum(v > 0 for v in changes), sum(v < 0 for v in changes)))
    print("ROBUSTNESS_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("bootstrap", "robustness"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--extended", action="store_true")
    cli.add_argument("--reuse", type=Path, nargs="+")
    cli.add_argument("--variants", nargs="+")
    cli.add_argument("--gpu-limit-mib", type=int)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.gpu_limit_mib is not None:
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(args.gpu_limit_mib * 2**20 / capacity)
    if args.mode == "bootstrap":
        bootstrap(args.root, args.output)
    else:
        robustness(args.root, args.output, args.extended, args.reuse, args.variants)
