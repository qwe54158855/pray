"""Reconcile complete fusion evaluations and summarize matched-image contrasts."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median


DATASETS = {"MSRS_official": 361, "RoadScene_paper": 50, "TNO_release25": 25}
METRICS = ("Qabf", "VIF", "SCD", "SSIM_255", "MI", "SF", "EN", "SD", "SSIM_legacy")
CONTRASTS = (
    ("seed29_full_vs_scratch", ("two_path_seed29", "baseline_seed29"), (1, -1)),
    ("seed41_full_vs_scratch", ("two_path_seed41", "baseline_seed41"), (1, -1)),
    ("full_vs_author_cddfuse", ("two_path_seed29", "CDDFuse_official"), (1, -1)),
    ("base_vs_gate", ("base_context_seed29", "simplegate_freq_cbam_seed29"), (1, -1)),
    ("detail_vs_gate", ("band_detail_seed29", "simplegate_freq_cbam_seed29"), (1, -1)),
    ("full_vs_gate", ("two_path_seed29", "simplegate_freq_cbam_seed29"), (1, -1)),
    ("detail_given_base", ("two_path_seed29", "base_context_seed29"), (1, -1)),
    ("base_given_detail", ("two_path_seed29", "band_detail_seed29"), (1, -1)),
    ("branch_interaction",
     ("two_path_seed29", "base_context_seed29", "band_detail_seed29",
      "simplegate_freq_cbam_seed29"), (1, -1, -1, 1)),
    ("directional_vs_shared", ("two_path_seed29", "two_path_shared_gate_seed29"), (1, -1)),
    ("seed41_detail_given_base", ("two_path_seed41", "base_context_seed41"), (1, -1)),
    ("seed41_base_vs_scratch", ("base_context_seed41", "baseline_seed41"), (1, -1)),
    ("seed41_directional_vs_shared", ("two_path_seed41", "two_path_shared_gate_seed41"), (1, -1)),
    ("full_vs_pcdfusion", ("two_path_seed29", "PCDFusion_author_weights"), (1, -1)),
    ("full_vs_sfdfuse", ("two_path_seed29", "SFDFuse_Zhang_author_weights"), (1, -1)),
)


def load_results(directory):
    summary = directory / "summary.csv"
    if not summary.is_file():
        return {}
    with summary.open(newline="", encoding="utf-8") as file:
        summaries = list(csv.DictReader(file))
    results = {}
    for result in summaries:
        dataset, model = result["dataset"], result["model"]
        if dataset not in DATASETS or int(result["count"]) != DATASETS[dataset]:
            raise ValueError(f"Unexpected dataset or count in {summary}: {dataset}, {model}")
        path = directory / dataset / model / "per_image.csv"
        if model == "PCDFusion_author_weights":
            path = directory / "per_image.csv"
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        scores = {row["image"]: tuple(float(row[metric]) for metric in METRICS) for row in rows}
        if len(scores) != len(rows) or len(rows) != DATASETS[dataset]:
            raise ValueError(f"Duplicate or missing image IDs in {path}")
        for i, metric in enumerate(METRICS):
            actual = mean(row[i] for row in scores.values())
            if not math.isclose(actual, float(result[metric]), abs_tol=1e-10, rel_tol=1e-10):
                raise ValueError(f"Per-image values disagree with {summary}: {model}, {metric}")
        results[dataset, model] = scores
    return results


def contrast_rows(data):
    for dataset in DATASETS:
        for name, models, weights in CONTRASTS:
            if any((dataset, model) not in data for model in models):
                continue
            values = [data[dataset, model] for model in models]
            keys = values[0].keys()
            if any(keys != scores.keys() for scores in values[1:]):
                raise ValueError(f"Unmatched image IDs for {dataset}, {name}")
            groups = {"all": sorted(keys)}
            if dataset == "MSRS_official" and all(key[-1:] in {"D", "N"} for key in keys):
                groups["day"] = [key for key in groups["all"] if key.endswith("D")]
                groups["night"] = [key for key in groups["all"] if key.endswith("N")]
            for group, ids in groups.items():
                if not ids:
                    continue
                for i, metric in enumerate(METRICS):
                    diff = [sum(w * score[key][i] for w, score in zip(weights, values))
                            for key in ids]
                    up = sum(x > 0 for x in diff)
                    down = sum(x < 0 for x in diff)
                    yield (dataset, group, name, metric, len(ids), mean(diff), median(diff),
                           up, down, len(ids) - up - down)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    data = {}
    for directory in args.sources:
        for key, scores in load_results(directory).items():
            if key in data and data[key] != scores:
                raise ValueError(f"Conflicting repeated result for {key} in {directory}")
            data[key] = scores
    if not data:
        raise ValueError("No complete dataset metrics were found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "subset", "contrast", "metric", "pairs",
                         "mean_change", "median_change", "higher", "lower", "tied"))
        writer.writerows(contrast_rows(data))
    temporary.replace(args.output)
    print(f"Verified {len(data)} dataset-model evaluations")


if __name__ == "__main__":
    main()
