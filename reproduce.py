"""Score saved predictions against the fixed golden set. No models or GPU required."""

import argparse
import csv
import json
from pathlib import Path

from evaluate import evaluate, read_index

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    manifest = read_index(ROOT / "data/team-manifest.jsonl")
    golden = read_index(ROOT / "data/golden.jsonl")
    reviewed = {int(pid) for pid in (ROOT / "data/reviewed-ids.txt").read_text().splitlines()}
    subsets = {"all_400": set(manifest), "reviewed_102": reviewed,
               "remaining_298": set(manifest) - reviewed}

    reports, table = {}, []
    for path in sorted((ROOT / "runs").glob("*.jsonl")):
        predictions = read_index(path)
        reports[path.stem] = {}
        for subset, ids in subsets.items():
            photos = {pid: row for pid, row in manifest.items() if pid in ids}
            result = evaluate(photos, golden, predictions)
            reports[path.stem][subset] = result["groups"]
            summary = result["groups"]["all"]
            table.append({"run": path.stem, "subset": subset, "photos": summary["photos"],
                          "errors": summary["errors"], **summary["iou_0.50"],
                          "f1_075": summary["iou_0.75"]["f1"],
                          "negative_fp_boxes": summary["negative_fp_boxes"]})

    table.sort(key=lambda row: (row["subset"], -row["f1"], row["run"]))
    with (args.output / "leaderboard.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (args.output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")
    for row in table:
        if row["subset"] == "all_400":
            print(f"{row['run']:25s} F1@0.50={row['f1']:.4f} F1@0.75={row['f1_075']:.4f} errors={row['errors']}")


if __name__ == "__main__":
    main()
