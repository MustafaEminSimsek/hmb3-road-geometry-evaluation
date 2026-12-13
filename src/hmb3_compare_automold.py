"""Build a mask-only comparison of the HMB3 augmentation archives."""

import argparse
from collections import Counter
import csv
import json

from hmb3_compare import (
    BOUNDARY_THRESHOLD, ROAD_THRESHOLD, dataset_summary, index_scores, mask_decision,
)
from hmb3_detect import RESULTS_DIR


DATASETS = {
    "instructpix2pix": RESULTS_DIR / "instructpix2pix" / "scan" / "uygunluk.csv",
    "lucyrestyle": RESULTS_DIR / "lucyrestyle" / "scan" / "uygunluk.csv",
    "automold": RESULTS_DIR / "automold" / "scan" / "uygunluk.csv",
}
FIELDS = ("jpeg", "road_iou", "boundary_iou", "otomatik_karar", "neden")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", action="store_true", help="Include the Qwen scan.")
    parser.add_argument("--automold-adv", action="store_true", help="Include AutoMold ADV and Qwen scans.")
    parser.add_argument("--lucyrestyle-adv", action="store_true",
                        help="Include LucyRestyle ADV and all earlier scans.")
    parser.add_argument("--qwen-adv", action="store_true", help="Include Qwen ADV and all earlier scans.")
    args = parser.parse_args()
    datasets = dict(DATASETS)
    if args.qwen or args.automold_adv or args.lucyrestyle_adv or args.qwen_adv:
        datasets["qwen"] = RESULTS_DIR / "qwen" / "scan" / "uygunluk.csv"
    if args.automold_adv or args.lucyrestyle_adv or args.qwen_adv:
        datasets["automold_adv"] = RESULTS_DIR / "automold_adv" / "scan" / "uygunluk.csv"
    if args.lucyrestyle_adv or args.qwen_adv:
        datasets["lucyrestyle_adv"] = RESULTS_DIR / "lucyrestyle_adv" / "scan" / "uygunluk.csv"
    if args.qwen_adv:
        datasets["qwen_adv"] = RESULTS_DIR / "qwen_adv" / "scan" / "uygunluk.csv"
    scores = {name: index_scores(path) for name, path in datasets.items()}
    reference = scores["instructpix2pix"]
    for name, dataset in scores.items():
        if dataset.keys() != reference.keys() or any(
            row["timestamp_ns"] != reference[frame]["timestamp_ns"]
            for frame, row in dataset.items()
        ):
            raise ValueError(f"Source frames do not match the reference: {name}")

    decisions = {
        name: [mask_decision(dataset[frame], use_boundary=True) for frame in sorted(reference)]
        for name, dataset in scores.items()
    }
    combinations = Counter(tuple(row["otomatik_karar"] for row in group)
                           for group in zip(*decisions.values()))
    summary = {
        "pair_count_per_dataset": len(reference),
        "road_threshold": ROAD_THRESHOLD,
        "boundary_threshold": BOUNDARY_THRESHOLD,
        "datasets": {name: dataset_summary(rows, ROAD_THRESHOLD)
                     for name, rows in decisions.items()},
        "all_datasets_pass": combinations[
            ("uygun",) * len(decisions)
        ],
        "decision_combinations": {"/".join(keys): count for keys, count in sorted(combinations.items())},
        "decision_combination_order": list(decisions),
    }
    if len(datasets) <= 4:
        legacy_key = "all_four_pass" if args.qwen else "all_three_pass"
        summary[legacy_key] = summary["all_datasets_pass"]

    for base in ("automold", "lucyrestyle", "qwen"):
        advanced = f"{base}_adv"
        if advanced not in decisions:
            continue
        transitions = Counter((a["otomatik_karar"], b["otomatik_karar"])
                              for a, b in zip(decisions[base], decisions[advanced]))
        summary[f"{base}_to_adv"] = {
            old: {new: transitions[old, new] for new in ("uygun", "uygunsuz", "inceleme")}
            for old in ("uygun", "uygunsuz", "inceleme")
        }
    output = RESULTS_DIR / ("genel_karsilastirma" if len(datasets) > 3 else "archive/comparison_with_automold")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "kare_bazinda_karsilastirma.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "timestamp_ns",
                         *(f"{name}_{field}" for name in decisions for field in FIELDS)))
        for group in zip(*decisions.values()):
            writer.writerow((group[0]["frame"], group[0]["timestamp_ns"],
                             *(row[field] for row in group for field in FIELDS)))

    for name, rows in decisions.items():
        dataset_output = RESULTS_DIR / name
        with (dataset_output / "uygunluk.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (dataset_output / "ozet.json").write_text(
            json.dumps(summary["datasets"][name], indent=2) + "\n", encoding="utf-8"
        )
    report = json.dumps(summary, indent=2)
    (output / "ozet.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
