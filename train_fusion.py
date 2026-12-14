"""Warm-start ablations for CDDFuse visible-light detail injection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from component_blocks import ADDONS, COMPONENTS
from two_path_fusion import BaseContextFusion, BandwiseDetailFusion, TWO_PATH_VARIANTS


def paired_paths(folder):
    def images(path):
        return {
            entry.stem: entry for entry in path.iterdir()
            if entry.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        }

    ir, vis = images(folder / "ir"), images(folder / "vi")
    if not ir or ir.keys() != vis.keys():
        raise ValueError(f"Unmatched IR and VIS images under {folder}")
    return ir, vis


def read_pair(paths):
    with Image.open(paths[0]) as image:
        ir = np.array(image.convert("L"))
    with Image.open(paths[1]) as image:
        vis = np.array(image.convert("L"))
    if ir.shape != vis.shape:
        raise ValueError(f"Different source dimensions: {paths}")
    return np.stack((ir, vis))


class PairedCrops(Dataset):
    def __init__(self, pairs, patch, seed, crops_per_pair):
        self.pairs = pairs
        self.patch = patch
        self.seed = seed
        self.crops_per_pair = crops_per_pair
        self.epoch = 0

    def __len__(self):
        return len(self.pairs) * self.crops_per_pair

    def __getitem__(self, item):
        image = self.pairs[item // self.crops_per_pair]
        _, h, w = image.shape
        rng = random.Random(self.seed + 1000003 * self.epoch + item)
        row = rng.randrange(h - self.patch + 1)
        col = rng.randrange(w - self.patch + 1)
        crop = image[:, row:row + self.patch, col:col + self.patch]
        return torch.from_numpy(crop.copy())


def binomial_kernel(weights):
    taps = torch.tensor(weights, dtype=torch.float32)
    kernel = torch.outer(taps, taps)
    return (kernel / kernel.sum())[None, None]


class DetailBranch(nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.gated = gated
        self.register_buffer("small", binomial_kernel([1, 2, 1]))
        self.register_buffer("large", binomial_kernel([1, 6, 15, 20, 15, 6, 1]))
        self.projection = nn.Conv2d(2, 64, 1, bias=False)
        nn.init.zeros_(self.projection.weight)

    @staticmethod
    def blur(image, kernel):
        radius = kernel.size(-1) // 2
        return F.conv2d(F.pad(image, (radius,) * 4, mode="reflect"), kernel)

    @staticmethod
    def gradient(image):
        padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
        dx = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
        dy = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
        return dx, dy

    def forward(self, visible):
        with torch.autocast(device_type="cuda", enabled=False):
            smooth = self.blur(visible.float(), self.small)
            coarse = self.blur(smooth, self.large)
            fine = visible.float() - smooth
            detail = torch.cat((fine, smooth - coarse), dim=1)
            if self.gated:
                dx, dy = self.gradient(smooth)
                cx, cy = self.gradient(coarse)
                energy = (dx.square() + dy.square() + 1e-8).sqrt()
                coarse_energy = (cx.square() + cy.square() + 1e-8).sqrt()
                agreement = ((dx * cx + dy * cy) / (energy * coarse_energy)).clamp(0, 1)
                local_noise = F.avg_pool2d(fine.abs(), 7, stride=1, padding=3,
                                           count_include_pad=False)
                confidence = (coarse_energy / (coarse_energy + 2 * local_noise + 1e-4))
                detail = detail * (agreement * confidence)
        return self.projection(detail)


class FusionModel(nn.Module):
    def __init__(self, upstream, variant, checkpoint):
        super().__init__()
        sys.path.insert(0, str(upstream))
        from net import (
            BaseFeatureExtraction, DetailFeatureExtraction, Restormer_Decoder,
            Restormer_Encoder,
        )
        self.encoder = Restormer_Encoder()
        self.decoder = Restormer_Decoder()
        self.base = BaseFeatureExtraction(dim=64, num_heads=8)
        self.detail = DetailFeatureExtraction(num_layers=1)
        if checkpoint is not None:
            self.load_upstream(checkpoint)
        self.branch = DetailBranch(variant == "gated") if variant in ("ungated", "gated") else None
        path_variant = variant
        if variant in TWO_PATH_VARIANTS:
            variant = "simplegate_freq_cbam"
        component = "simplegate" if variant in ADDONS else variant
        self.component = COMPONENTS[component](64) if component in COMPONENTS else None
        self.addon = ADDONS[variant](64) if variant in ADDONS else None
        self.addon_uses_sources = variant in (
            "simplegate_cbam_haar", "simplegate_freq_cbam", "simplegate_directional_cbam",
        )
        self.base_adapter = (BaseContextFusion()
                             if path_variant in ("base_context", "two_path", "two_path_shared_gate")
                             else None)
        self.detail_adapter = (
            BandwiseDetailFusion(shared_band_gate=path_variant == "two_path_shared_gate")
            if path_variant in ("band_detail", "two_path", "two_path_shared_gate") else None
        )

    def load_upstream(self, checkpoint):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for names, layer in (
            (("CDDF_Encoder", "DIDF_Encoder"), self.encoder),
            (("CDDF_Decoder", "DIDF_Decoder"), self.decoder),
            (("BaseFuseLayer",), self.base), (("DetailFuseLayer",), self.detail),
        ):
            name = next((key for key in names if key in weights), None)
            if name is None:
                raise KeyError(f"Checkpoint is missing {names}")
            layer.load_state_dict(
                {key.removeprefix("module."): value for key, value in weights[name].items()}
            )

    def forward(self, ir, vis):
        ir_base, ir_detail, _ = self.encoder(ir)
        vis_base, vis_detail, _ = self.encoder(vis)
        base_input = (ir_base + vis_base if self.base_adapter is None
                      else self.base_adapter(ir_base, vis_base, ir, vis))
        detail_input = (ir_detail + vis_detail if self.detail_adapter is None
                        else self.detail_adapter(ir_detail, vis_detail, ir, vis))
        detail = self.detail(detail_input)
        if self.branch is not None:
            detail = detail + self.branch(vis)
        if self.component is not None:
            detail = self.component(detail)
        if self.addon is not None:
            detail = self.addon(detail, vis, ir) if self.addon_uses_sources else self.addon(detail)
        output, _ = self.decoder(vis, self.base(base_input), detail)
        return output, (ir_base, vis_base, ir_detail, vis_detail)


def add_noise(visible, generator, training):
    shape = (visible.shape[0], 1, 1, 1)
    if training:
        strength = torch.rand(shape, device=visible.device, generator=generator)
        active = torch.rand(shape, device=visible.device, generator=generator) < 0.6
        strength = (0.008 + 0.027 * strength) * active
    else:
        strength = 0.025
    noise = torch.randn(visible.shape, device=visible.device, generator=generator)
    return (visible + noise * strength * (1.0 - 0.6 * visible)).clamp(0, 1)


def device_pair(batch):
    scaled = batch.to("cuda", non_blocking=True).float().div_(255)
    return scaled[:, :1], scaled[:, 1:]


def train_step(model, criterion, correlation, optimizer, ir, vis, generator):
    noisy = add_noise(vis, generator, training=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output, features = model(ir, noisy)
    with torch.autocast("cuda", enabled=False):
        ir_base, vis_base, ir_detail, vis_detail = (value.float() for value in features)
        base_corr = correlation(ir_base, vis_base)
        detail_corr = correlation(ir_detail, vis_detail)
        fusion, _, _ = criterion(vis, ir, output.float())
        loss = fusion + 2 * detail_corr.square() / (1.01 + base_corr)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(model.parameters(), 0.01)
    if not torch.isfinite(grad) or not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss or gradient")
    optimizer.step()
    return float(loss.detach())


def setup(args, variant):
    torch.manual_seed(args.seed)
    model = FusionModel(args.upstream, variant, args.weights).cuda()
    if args.parent is not None:
        parent = torch.load(args.parent, map_location="cpu", weights_only=True)
        if parent["epoch"] != args.epoch_offset or parent["config"]["seed"] != args.seed:
            raise ValueError(f"Wrong parent checkpoint for seed {args.seed}: {args.parent}")
        missing, unexpected = model.load_state_dict(parent["model"], strict=False)
        new_namespaces = ("addon.", "base_adapter.", "detail_adapter.")
        if unexpected or any(not key.startswith(new_namespaces) for key in missing):
            raise ValueError(f"Incompatible parent checkpoint: {missing}, {unexpected}")
    from utils.loss import Fusionloss, cc
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True)
    return model, Fusionloss().cuda(), cc, optimizer


def profile(args):
    measured = []
    capacity = torch.cuda.get_device_properties(0).total_memory
    for batch in args.candidates:
        model = criterion = optimizer = gen = ir = vis = None
        try:
            model, criterion, corr, optimizer = setup(args, "gated")
            gen = torch.Generator(device="cuda").manual_seed(args.seed)
            ir = torch.rand(batch, 1, args.patch, args.patch, device="cuda", generator=gen)
            vis = torch.rand_like(ir)
            for _ in range(2):
                train_step(model, criterion, corr, optimizer, ir, vis, gen)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(5):
                train_step(model, criterion, corr, optimizer, ir, vis, gen)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            reserved = torch.cuda.max_memory_reserved()
            result = {
                "batch": batch, "patches_s": round(batch * 5 / seconds, 2),
                "peak_reserved_mib": round(reserved / 2**20),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "fraction": round(reserved / capacity, 3),
            }
            measured.append(result)
            print(json.dumps(result), flush=True)
            if reserved / capacity > 0.86:
                break
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"batch": batch, "status": "oom"}), flush=True)
            break
        finally:
            del model, criterion, optimizer, gen, ir, vis
            gc.collect()
            torch.cuda.empty_cache()
    usable = [row for row in measured if row["fraction"] <= 0.86]
    best = max(usable, key=lambda row: row["patches_s"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "profile.json").write_text(
        json.dumps({"selected": best, "measured": measured}, indent=2), encoding="utf-8"
    )
    print("Selected", best, flush=True)


@torch.no_grad()
def validate(model, criterion, loader, seed):
    model.eval()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    clean_loss = noisy_loss = change = examples = 0
    for batch in loader:
        ir, clean = device_pair(batch)
        noisy = add_noise(clean, rng, training=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            clean_fused, _ = model(ir, clean)
            noisy_fused, _ = model(ir, noisy)
        clean_fused, noisy_fused = clean_fused.float(), noisy_fused.float()
        n = len(batch)
        clean_loss += n * float(criterion(clean, ir, clean_fused)[0])
        noisy_loss += n * float(criterion(clean, ir, noisy_fused)[0])
        change += n * float((clean_fused - noisy_fused).abs().mean())
        examples += n
    return {
        "clean_fusion_loss": clean_loss / examples,
        "noisy_fusion_loss": noisy_loss / examples,
        "output_change_mae": change / examples,
    }


def prepare_data(args):
    ir, vis = paired_paths(args.data / "train")
    test_ir, _ = paired_paths(args.data / "test")
    if len(ir) != 1083 or len(test_ir) != 361 or ir.keys() & test_ir.keys():
        raise ValueError("Expected disjoint official MSRS train/test counts 1083/361")
    ids = sorted(ir)
    random.Random(args.split_seed).shuffle(ids)
    val_ids, train_ids = ids[:96], ids[96:]
    with ThreadPoolExecutor(max_workers=12) as pool:
        images = list(pool.map(read_pair, ((ir[i], vis[i]) for i in ids)))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "split.json").write_text(
        json.dumps({"train": train_ids, "validation": val_ids, "test": sorted(test_ir)},
                   indent=2), encoding="utf-8"
    )
    print(f"MSRS: {len(train_ids)} train, {len(val_ids)} validation, {len(test_ir)} held-out test",
          flush=True)
    return (
        PairedCrops(images[96:], args.patch, args.seed, 2),
        PairedCrops(images[:96], args.patch, args.split_seed + 123, 1),
    )


def save_checkpoint(folder, name, model, optimizer, epoch, step, args, metrics):
    path = folder / name
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "epoch": epoch, "step": step, "metrics": metrics,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
    }, tmp)
    os.replace(tmp, path)


def train(args):
    train_data, val_data = prepare_data(args)
    batch = json.loads((args.output / "profile.json").read_text(
        encoding="utf-8"))["selected"]["batch"]
    val_loader = DataLoader(val_data, batch_size=batch, pin_memory=True)
    for variant in args.variants:
        folder = args.output / variant
        folder.mkdir(exist_ok=True)
        model, criterion, corr, optimizer = setup(args, variant)
        study_seed = args.seed + 1009 * args.epoch_offset
        rng = torch.Generator(device="cuda").manual_seed(study_seed)
        shuffle = torch.Generator().manual_seed(study_seed)
        loader = DataLoader(train_data, batch_size=batch, shuffle=True, generator=shuffle,
                            num_workers=args.workers, pin_memory=True)
        parameters = sum(p.numel() for p in model.parameters())
        print(f"{variant}: starting {args.epochs} epochs, batch={batch}, "
              f"parameters={parameters}", flush=True)
        step = 0
        with (folder / "metrics.jsonl").open("w", encoding="utf-8") as log:
            for epoch in range(args.epoch_offset + 1, args.epoch_offset + args.epochs + 1):
                train_data.epoch = epoch
                model.train()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for raw in loader:
                    ir, vis = device_pair(raw)
                    loss = train_step(model, criterion, corr, optimizer, ir, vis, rng)
                    step += 1
                    if step == 1 or step % 20 == 0:
                        print(f"{variant} epoch={epoch} step={step} loss={loss:.5f}", flush=True)
                    if step == 20:
                        save_checkpoint(folder, "step-20.pth", model, optimizer,
                                        epoch, step, args, {"train_loss": loss})
                metrics = validate(model, criterion, val_loader, args.split_seed + 42)
                metrics.update(epoch=epoch, step=step, seconds=round(time.perf_counter()-start, 2),
                               parameters=parameters,
                               peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                               peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
                print(variant, json.dumps(metrics), flush=True)
                log.write(json.dumps(metrics) + "\n")
                log.flush()
                save_checkpoint(folder, f"epoch-{epoch}.pth", model, optimizer,
                                epoch, step, args, metrics)
        del model, criterion, optimizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["profile", "train"])
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--split-seed", type=int, default=17)
    cli.add_argument("--patch", type=int, default=128)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--parent", type=Path)
    cli.add_argument("--epoch-offset", type=int, default=0)
    cli.add_argument("--variants", nargs="+",
                     choices=("baseline", "ungated", "gated", *COMPONENTS, *ADDONS,
                              *TWO_PATH_VARIANTS),
                     default=("baseline", "ungated", "gated"))
    cli.add_argument("--lr", type=float, default=3e-5)
    cli.add_argument("--candidates", type=int, nargs="+", default=[8, 12, 16, 20, 24, 28, 32])
    arguments = cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if arguments.mode == "profile":
        profile(arguments)
    else:
        train(arguments)
