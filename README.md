# Dual-path infrared and visible image fusion

Training and evaluation code for a dual-path extension of CDDFuse. The model uses a contextual base path and a bandwise detail path. This repository contains the implementation, the principal result tables, and instructions for reproducing the same-protocol comparison.

## Checkpoints

Download the two seed archives from the [v1.0.0 release](https://github.com/qwe54158855/pray/releases/tag/v1.0.0). Extract them into the repository root. Each archive preserves the path `runs/cddfuse-scratch/seed<seed>/<variant>/latest.pth`.

| Seed | Epoch | Variants |
|---|---:|---|
| 29 | 120 | baseline, two_path, base_context, band_detail, simplegate_freq_cbam, two_path_shared_gate |
| 41 | 120 | baseline, two_path, base_context |

The `baseline` checkpoints are CDDFuse models trained from random initialization under the same training protocol. Individual checkpoint hashes are in [CHECKPOINT-SHA256.txt](CHECKPOINT-SHA256.txt). Use `sha256sum -c CHECKPOINT-SHA256.txt` after extracting both archives.

## Setup and data

The experiment environment used Python 3.10 and PyTorch 2.1.2 with CUDA 12.1. Install the matching PyTorch build for your platform, then run `pip install -r requirements.txt` in the repository root.

```sh
git clone https://github.com/Zhaozixiang1228/MMIF-CDDFuse.git code/MMIF-CDDFuse-main
git -C code/MMIF-CDDFuse-main checkout 73681d28f6100461f1b214ecf77a93b495be227b
```

Obtain the official CDDFuse checkpoint from the upstream repository and place it at `code/MMIF-CDDFuse-main/models/CDDFuse_IVF.pth`. Obtain [MSRS](https://github.com/Linfeng-Tang/MSRS) separately and place the official splits in `datasets/MSRS/train` and `datasets/MSRS/test`. The scripts expect paired `ir` and `vi` directories with matching filename stems. Evaluation uses 361 MSRS pairs and the 50 RoadScene and 25 TNO pairs supplied in the upstream CDDFuse repository. The evaluated sample IDs are listed in [the Seed 29 protocol](results/seed29-ablation-protocol.json).

## Reproduce the evaluation

```sh
python compare_cddfuse.py --root . --suite scratch --device cuda --output eval-main
python compare_cddfuse.py --root . --suite scratch --device cuda --scratch-seed 29 --ablation --matched-baseline baseline --output eval-ablation-29
python compare_cddfuse.py --root . --suite scratch --device cuda --scratch-seed 41 --scratch-variants baseline base_context two_path --matched-baseline baseline --output eval-ablation-41
```

Use `--device cpu` if CUDA is unavailable. Each output directory must be new. The scripts write per-image and aggregate scores. [The two-seed summary](results/two-seed-summary.csv) reports the mean across seeds 29 and 41. `SSIM_255` sums the two source-wise SSIM values computed with an 8-bit data range.

## Retrain

```sh
python train_scratch.py --upstream code/MMIF-CDDFuse-main --data datasets/MSRS --output runs/retrained --seed 29
```

Repeat with `--seed 41`. The default trains the baseline and dual-path models using a shared 40-epoch reconstruction stage followed by 80 epochs of fusion training. Select individual variants with `--variant`. Training uses CUDA with BF16 support.

## Attribution and scope

This repository's original source is available under [the MIT License](LICENSE). The upstream CDDFuse implementation, author checkpoints, datasets, and external comparison models are obtained separately from their respective authors and remain subject to their own terms. The release includes the two-seed CDDFuse and dual-path checkpoints and the listed internal ablations.
