"""Train matched CDDFuse variants with the released two-stage protocol."""

import argparse
from itertools import chain
import json
import math
from pathlib import Path
import time

import kornia
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from train_fusion import FusionModel, paired_paths


PHASE1 = 40
TOTAL_EPOCHS = 120
SEEDS = (29, 41)
VARIANTS = ("baseline", "two_path")
ABLATIONS = ("simplegate_freq_cbam", "base_context", "band_detail", "two_path_shared_gate")


def build_patches(folder, output):
    path = output / "patches-128-stride-200.npy"
    if path.is_file():
        return np.load(path, mmap_mode="r")
    ir_paths, vis_paths = paired_paths(folder / "train")
    test_paths, _ = paired_paths(folder / "test")
    if len(ir_paths) != 1083 or len(test_paths) != 361 or ir_paths.keys() & test_paths.keys():
        raise ValueError("Expected 1083 train and 361 disjoint MSRS test pairs")
    patches = []
    for name in sorted(ir_paths):
        with Image.open(ir_paths[name]) as image:
            ir = np.asarray(image.convert("L"), dtype=np.float32) / 255
        with Image.open(vis_paths[name]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        vis = rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114
        if ir.shape != vis.shape:
            raise ValueError(f"Mismatched IR/VIS sizes for {name}")
        height, width = ir.shape
        for row in range(0, height - 127, 200):
            for col in range(0, width - 127, 200):
                crops = np.stack((ir[row:row + 128, col:col + 128],
                                  vis[row:row + 128, col:col + 128]))
                lo, hi = np.percentile(crops, (10, 90), axis=(1, 2))
                if np.all(hi > 0) and np.all((hi - lo) >= 0.1 * hi):
                    patches.append(crops)
    if not patches:
        raise ValueError("No training patches passed the contrast filter")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.save(file, np.stack(patches))
    tmp.replace(path)
    (output / "split.json").write_text(json.dumps(
        {"train": sorted(ir_paths), "test": sorted(test_paths)}, indent=2), encoding="utf-8")
    return np.load(path, mmap_mode="r")


class Patches(torch.utils.data.Dataset):
    def __init__(self, array):
        self.array = array

    def __len__(self):
        return len(self.array)

    def __getitem__(self, index):
        return torch.from_numpy(self.array[index].copy())


def module_parameters(model, fusion):
    groups = [list(model.encoder.parameters()), list(model.decoder.parameters())]
    if fusion:
        groups.append(list(chain.from_iterable(
            module.parameters() for module in (model.base, model.base_adapter) if module is not None)))
        groups.append(list(chain.from_iterable(
            module.parameters() for module in
            (model.detail, model.detail_adapter, model.component, model.addon) if module is not None)))
    return groups


def objectives(model, batch, fusion, ssim, gradient, criterion, cc):
    ir, vis = batch[:, :1], batch[:, 1:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if fusion:
            fused, features = model(ir, vis)
        else:
            vis_base, vis_detail, _ = model.encoder(vis)
            ir_base, ir_detail, _ = model.encoder(ir)
            recon_vis, _ = model.decoder(vis, vis_base, vis_detail)
            recon_ir, _ = model.decoder(ir, ir_base, ir_detail)
            features = ir_base, vis_base, ir_detail, vis_detail
    ir_base, vis_base, ir_detail, vis_detail = (part.float() for part in features)
    decomposition = 2 * cc(ir_detail, vis_detail).square() / (1.01 + cc(ir_base, vis_base))
    if fusion:
        return criterion(vis, ir, fused.float())[0] + decomposition
    recon_vis, recon_ir = recon_vis.float(), recon_ir.float()
    return (5 * ssim(vis, recon_vis) + F.mse_loss(vis, recon_vis)
            + 5 * ssim(ir, recon_ir) + F.mse_loss(ir, recon_ir)
            + 5 * F.l1_loss(gradient(vis), gradient(recon_vis)) + decomposition)


def run_stage(args, data, seed, variant, phase1_path=None):
    fusion = phase1_path is not None
    stage = variant if fusion else "phase1"
    start, end = (PHASE1 + 1, args.until) if fusion else (1, PHASE1)
    folder = args.output / f"seed{seed}" / stage
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / "latest.pth"
    torch.manual_seed(seed)
    model = FusionModel(args.upstream, variant, None).cuda()
    from utils.loss import Fusionloss, cc

    groups = module_parameters(model, fusion)
    optimizers = [torch.optim.Adam(group, lr=1e-4, fused=True) for group in groups]
    schedulers = [torch.optim.lr_scheduler.StepLR(opt, 20, gamma=0.5) for opt in optimizers]
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["seed"] != seed or saved["stage"] != stage or saved["batch"] != args.batch:
            raise ValueError(f"Incompatible progress checkpoint: {state_path}")
        model.load_state_dict(saved["model"])
        for optimizer, state in zip(optimizers, saved["optimizers"]):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers, saved["schedulers"]):
            scheduler.load_state_dict(state)
        start = saved["epoch"] + 1
    elif fusion:
        phase1 = torch.load(phase1_path, map_location="cpu", weights_only=True)
        if phase1["seed"] != seed or phase1["epoch"] != PHASE1:
            raise ValueError(f"Incomplete phase I checkpoint: {phase1_path}")
        missing, unexpected = model.load_state_dict(phase1["model"], strict=False)
        if unexpected or any(not key.startswith(("component.", "addon.", "base_adapter.",
                                                 "detail_adapter.")) for key in missing):
            raise ValueError(f"Incompatible phase I checkpoint: {missing}, {unexpected}")
        for optimizer, state in zip(optimizers[:2], phase1["optimizers"]):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers[:2], phase1["schedulers"]):
            scheduler.load_state_dict(state)
    ssim = kornia.losses.SSIM(11, reduction="mean").cuda()
    gradient = kornia.filters.SpatialGradient().cuda()
    criterion = Fusionloss().cuda()
    workers = torch.Generator().manual_seed(seed)
    shuffle = torch.utils.data.RandomSampler(data, generator=workers)
    loader = DataLoader(data, batch_size=args.batch, sampler=shuffle, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    print(f"seed={seed} stage={stage} epochs={start}..{end} steps_per_epoch={len(loader)}",
          flush=True)
    for epoch in range(start, end + 1):
        workers.manual_seed(seed * 1009 + epoch)
        elapsed = time.perf_counter()
        total = 0.
        for step, batch in enumerate(loader, 1):
            batch = batch.cuda(non_blocking=True)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            loss = objectives(model, batch, fusion, ssim, gradient, criterion, cc)
            loss.backward()
            for group in groups:
                torch.nn.utils.clip_grad_norm_(group, 0.01, error_if_nonfinite=True)
            for opt in optimizers:
                opt.step()
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {step}")
            total += value * len(batch)
            if step in (1, 20) or step % 100 == 0:
                print(f"seed={seed} stage={stage} epoch={epoch} step={step}/{len(loader)} loss={value:.5f}",
                      flush=True)
        for scheduler in schedulers:
            scheduler.step()
            for group in scheduler.optimizer.param_groups:
                group["lr"] = max(group["lr"], 1e-6)
        metrics = {"seed": seed, "stage": stage, "epoch": epoch, "train_loss": total / len(data),
                   "seconds": round(time.perf_counter() - elapsed, 2)}
        tmp = state_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "epoch": epoch, "seed": seed, "stage": stage,
                    "batch": args.batch, "metrics": metrics,
                    "optimizers": [opt.state_dict() for opt in optimizers],
                    "schedulers": [schedule.state_dict() for schedule in schedulers]}, tmp)
        tmp.replace(state_path)
        with (folder / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
    return state_path


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    data = Patches(build_patches(args.data, args.output))
    print(f"MSRS 1083 train pairs, 361 held out; eligible aligned patches={len(data)}", flush=True)
    if args.prepare:
        return
    seeds = SEEDS if args.seed is None else (args.seed,)
    variants = VARIANTS if args.variant is None else (args.variant,)
    for seed in seeds:
        phase1_path = run_stage(args, data, seed, "baseline")
        torch.cuda.empty_cache()
        for variant in variants:
            run_stage(args, data, seed, variant, phase1_path)
            torch.cuda.empty_cache()
    print("CDDFUSE_SCRATCH_TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--variant", choices=VARIANTS + ABLATIONS)
    cli.add_argument("--until", type=int, choices=range(PHASE1 + 1, TOTAL_EPOCHS + 1),
                     default=TOTAL_EPOCHS, metavar="EPOCH")
    main(cli.parse_args())
