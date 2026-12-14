"""Evaluate CDDFuse and matched experiments on the same full-image pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from PIL import Image
import torch
from skimage.metrics import structural_similarity

from train_fusion import FusionModel, paired_paths


VARIANTS = ("simplegate_freq_cbam", "base_context", "band_detail", "two_path")
METRICS = ("EN", "SD", "SF", "MI", "SCD", "VIF", "Qabf", "SSIM_legacy", "SSIM_255")


def digest(path):
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def chosen_checkpoints(root):
    """Use validation only. Ties select the earlier training epoch."""
    choices = [("CDDFuse_official", "baseline", None)]
    for seed in (29, 41):
        for variant in VARIANTS:
            directory = root / "runs" / f"msrs-two-path-formal-seed{seed}" / variant
            with (directory / "metrics.jsonl").open(encoding="utf-8") as file:
                rows = [json.loads(line) for line in file if line.strip()]
            if len(rows) != 12 or [r["epoch"] for r in rows] != list(range(6, 18)):
                raise ValueError(f"Incomplete matched training schedule: {directory}")
            best = min(rows, key=lambda r: (0.5 * (r["clean_fusion_loss"] + r["noisy_fusion_loss"]),
                                           r["epoch"]))
            path = directory / f"epoch-{best['epoch']}.pth"
            choices.append((f"{variant}_seed{seed}", variant, path))
    return choices


def score_image(evaluator, ir, vis, fused):
    legacy = sum(structural_similarity(fused, source, data_range=2) for source in (ir, vis))
    fixed = sum(structural_similarity(fused, source, data_range=255) for source in (ir, vis))
    values = (
        evaluator.EN(fused), evaluator.SD(fused), evaluator.SF(fused),
        evaluator.MI(fused, ir, vis), evaluator.SCD(fused, ir, vis),
        evaluator.VIFF(fused, ir, vis), evaluator.Qabf(fused, ir, vis), legacy, fixed,
    )
    values = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError(f"Invalid fusion metrics: {values}")
    return values


@torch.inference_mode()
def fuse(model, ir, vis, device):
    parts = [torch.from_numpy(x.copy())[None, None].to(device).div_(255)
             for x in (ir, vis)]
    fused, _ = model(*parts)
    lo, hi = fused.amin(), fused.amax()
    return ((fused - lo) / (hi - lo).clamp_min(1e-8) * 255).squeeze().cpu().numpy()


def evaluate_model(model, pairs, dataset, label, args, evaluator, read_gray):
    folder = args.output / dataset / label
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", *METRICS))
        rows = []
        with ThreadPoolExecutor(max_workers=args.metric_workers) as pool:
            pending = []
            for name, ir_path, vis_path in pairs:
                ir, vis = (read_gray(str(p), "GRAY") for p in (ir_path, vis_path))
                if ir.shape != vis.shape:
                    raise ValueError(f"Unmatched image size for {name}")
                fused = fuse(model, ir, vis, args.device)
                fused = np.clip(np.rint(fused) if args.round_output else fused, 0, 255).astype(np.uint8)
                Image.fromarray(fused).save(folder / f"{name}.png")
                pending.append((name, pool.submit(score_image, evaluator, ir, vis,
                                                   fused.astype(np.float32))))
                if len(pending) >= 2 * args.metric_workers:
                    previous, future = pending.pop(0)
                    row = future.result()
                    writer.writerow((previous, *row))
                    rows.append(row)
            for name, future in pending:
                row = future.result()
                writer.writerow((name, *row))
                rows.append(row)
    result = dict(zip(METRICS, (mean(column) for column in zip(*rows))))
    print(dataset, label, len(rows), json.dumps(result), flush=True)
    return {"dataset": dataset, "model": label, "count": len(rows), **result}


def scratch_checkpoints(root, seeds, epoch, interim, variants):
    choices = [("CDDFuse_official", "baseline", None)]
    for seed in seeds:
        for variant in variants:
            filename = "first-look.pth" if interim and variant == "baseline" else "latest.pth"
            path = root / "runs" / "cddfuse-scratch" / f"seed{seed}" / variant / filename
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["epoch"], state["seed"], state["stage"]) != (epoch, seed, variant):
                raise ValueError(f"Expected epoch {epoch} for seed {seed} {variant}: {path}")
            choices.append((f"{variant}_seed{seed}", variant, path))
    return choices


def write_model_comparisons(output, results, variants, matched_baseline, seeds=(29, 41)):
    """Report individual seed scores and mean deltas on each fixed test set."""
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "count", "variant", "metric", *(f"seed{s}" for s in seeds),
                         "mean", "CDDFuse_official", "delta_vs_official",
                         "matched_baseline_mean", "delta_vs_matched_baseline"))
        for dataset, scores in results.items():
            official = scores["CDDFuse_official"]
            for metric in METRICS:
                parent = mean(scores[f"{matched_baseline}_seed{s}"][metric] for s in seeds)
                for variant in variants:
                    values = [scores[f"{variant}_seed{s}"][metric] for s in seeds]
                    average = mean(values)
                    writer.writerow((dataset, official["count"], variant, metric, *values,
                                     average, official[metric], average - official[metric],
                                     parent, average - parent))


def main(args):
    upstream = args.root / "code" / "MMIF-CDDFuse-main"
    sys.path.insert(0, str(upstream))
    from utils.Evaluator import Evaluator, image_read_cv2

    weights = upstream / "models" / "CDDFuse_IVF.pth"
    originals = ("CDDFuse_official", "baseline", None)
    choices = [originals]
    selection = "author's released checkpoint"
    if args.suite == "formal":
        choices = chosen_checkpoints(args.root)
        selection = "minimum mean of clean and noisy validation losses"
    if args.suite == "scratch":
        from train_scratch import ABLATIONS, SEEDS, TOTAL_EPOCHS, VARIANTS as scratch_variants

        seeds = SEEDS if args.scratch_seed is None else (args.scratch_seed,)
        epoch = TOTAL_EPOCHS if args.first_look_epoch is None else args.first_look_epoch
        variants = scratch_variants + (ABLATIONS if args.ablation else ())
        if args.scratch_variants is not None:
            variants = tuple(args.scratch_variants)
        choices = scratch_checkpoints(args.root, seeds, epoch, args.first_look_epoch is not None, variants)
        selection = f"fixed epoch {epoch} of both randomly initialized runs per seed"
    test_sets = {
        "RoadScene_paper": (upstream / "test_img" / "RoadScene", 50),
        "TNO_release25": (upstream / "test_img" / "TNO", 25),
    }
    if args.suite in ("formal", "scratch"):
        test_sets["MSRS_official"] = (args.root / "datasets" / "MSRS" / "test", 361)
    if args.first_look_epoch is not None:
        test_sets = {"RoadScene_paper": test_sets["RoadScene_paper"]}
    prepared = {}
    for name, (folder, count) in test_sets.items():
        ir, vis = paired_paths(folder)
        if len(ir) != count:
            raise ValueError(f"Unexpected paper subset size for {name}: {len(ir)}")
        prepared[name] = [(item, ir[item], vis[item]) for item in sorted(ir)]
        if args.suite == "smoke":
            prepared[name] = prepared[name][:1]
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "suite": args.suite, "device": args.device, "round_output": args.round_output,
        "official_checkpoint_sha256": digest(weights),
        "datasets": {name: [item for item, _, _ in pairs] for name, pairs in prepared.items()},
        "checkpoints": {name: {"path": str(path or weights), "sha256": digest(path or weights)}
                        for name, _, path in choices},
        "checkpoint_selection": selection,
    }
    (args.output / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results = {name: {} for name in prepared}
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("dataset", "model", "count", *METRICS))
        writer.writeheader()
        for label, variant, checkpoint in choices:
            model = FusionModel(upstream, variant, weights if checkpoint is None else None)
            if checkpoint is not None:
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(state["model"])
            model.to(args.device).eval()
            for name, pairs in prepared.items():
                row = evaluate_model(model, pairs, name, label, args, Evaluator, image_read_cv2)
                results[name][label] = row
                writer.writerow(row)
                file.flush()
            del model
            if args.device == "cuda":
                torch.cuda.empty_cache()
    if args.suite == "formal":
        write_model_comparisons(args.output, results, VARIANTS, "simplegate_freq_cbam")
    if args.suite == "scratch":
        matched = args.matched_baseline or ("simplegate_freq_cbam" if args.ablation else "baseline")
        write_model_comparisons(args.output, results, variants, matched, seeds)
    print("CDDFUSE_COMPARISON_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "reference", "formal", "scratch"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--metric-workers", type=int, default=4)
    parser.add_argument("--round-output", action="store_true")
    parser.add_argument("--scratch-seed", type=int, choices=(29, 41))
    parser.add_argument("--first-look-epoch", type=int)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--scratch-variants", nargs="+",
                        choices=("baseline", "two_path", "simplegate_freq_cbam",
                                 "base_context", "band_detail", "two_path_shared_gate"))
    parser.add_argument("--matched-baseline")
    args = parser.parse_args()
    if args.scratch_variants is not None:
        if args.suite != "scratch" or args.first_look_epoch is not None:
            parser.error("--scratch-variants requires a full-budget scratch evaluation")
        if (args.matched_baseline or "baseline") not in args.scratch_variants:
            parser.error("The matched baseline must appear in --scratch-variants")
    if args.scratch_seed is not None and args.suite != "scratch":
        parser.error("--scratch-seed requires the scratch suite")
    if args.ablation and (args.suite != "scratch" or args.first_look_epoch is not None):
        parser.error("--ablation requires the scratch suite at the full training budget")
    if args.first_look_epoch is not None and (args.scratch_seed is None
                                             or not 41 <= args.first_look_epoch < 120):
        parser.error("--first-look-epoch requires one scratch seed and epoch 41–119")
    torch.set_num_threads(args.threads)
    main(args)
