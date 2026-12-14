"""Measure full-image FP32 inference cost under a fixed input and checkpoint."""

import argparse
import csv
import gc
from pathlib import Path
from statistics import median

import torch

from train_fusion import FusionModel


def main(root, output):
    torch.set_num_threads(4)
    torch.manual_seed(17)
    height, width = 480, 640
    ir = torch.rand(1, 1, height, width, device="cuda")
    vis = torch.rand_like(ir)
    variants = ("baseline", "simplegate_freq_cbam", "base_context",
                "band_detail", "two_path_shared_gate", "two_path")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "seed", "checkpoint_epoch", "height", "width", "batch",
                         "precision", "warmup", "measurements", "median_ms", "p95_ms",
                         "peak_allocated_mib", "peak_reserved_mib", "parameters", "device"))
        for variant in variants:
            state = torch.load(root / "runs/cddfuse-scratch/seed29" / variant / "latest.pth",
                               map_location="cpu", weights_only=True)
            assert (state["epoch"], state["seed"], state["stage"]) == (120, 29, variant)
            model = FusionModel(root / "code/MMIF-CDDFuse-main", variant, None)
            model.load_state_dict(state["model"])
            model.cuda().eval()
            with torch.inference_mode():
                for _ in range(10):
                    model(ir, vis)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                timings = []
                for _ in range(30):
                    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    result, _ = model(ir, vis)
                    stop.record()
                    stop.synchronize()
                    timings.append(start.elapsed_time(stop))
                    del result
            writer.writerow((variant, 29, 120, height, width, 1, "FP32", 10, 30,
                             median(timings), sorted(timings)[28],
                             torch.cuda.max_memory_allocated() / 2**20,
                             torch.cuda.max_memory_reserved() / 2**20,
                             sum(p.numel() for p in model.parameters()),
                             torch.cuda.get_device_name(0)))
            file.flush()
            print(variant, median(timings), flush=True)
            del model, state
            gc.collect()
            torch.cuda.empty_cache()
    temporary.replace(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    main(args.root, args.output)
