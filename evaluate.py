import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from collect import jsonl, read_rows

FIELDS = ("left", "top", "width", "height")


def read_index(path):
    return {row["photo_id"]: row for row in read_rows(path)}


def corners(box):
    left, top, width, height = (box[field] for field in FIELDS)
    return left, top, min(left + width, 1.0), min(top + height, 1.0)


def iou(a, b):
    left_a, top_a, right_a, bottom_a = a
    left_b, top_b, right_b, bottom_b = b
    width = max(0, min(right_a, right_b) - max(left_a, left_b))
    height = max(0, min(bottom_a, bottom_b) - max(top_a, top_b))
    intersection = width * height
    union = (right_a-left_a)*(bottom_a-top_a) + (right_b-left_b)*(bottom_b-top_b) - intersection
    return intersection / union


def matched_count(truth, predictions, minimum):
    """Maximum one-to-one matching of boxes with IoU above the threshold."""
    adjacent = [[j for j, actual in enumerate(truth) if iou(predicted, actual) >= minimum]
                for predicted in predictions]
    matched_predictions = {}

    def augment(prediction, visited):
        for target in adjacent[prediction]:
            if target in visited:
                continue
            visited.add(target)
            last_prediction = matched_predictions.get(target)
            if last_prediction is None or augment(last_prediction, visited):
                matched_predictions[target] = prediction
                return True
        return False

    for prediction in range(len(predictions)):
        augment(prediction, set())
    return len(matched_predictions)


def counts(truth, predicted, threshold):
    matched = matched_count(truth, predicted, threshold)
    return Counter(tp=matched, fp=len(predicted)-matched, fn=len(truth)-matched)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(total):
    tp, fp, fn = (total[field] for field in ("tp", "fp", "fn"))
    return {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp+fp),
            "recall": ratio(tp, tp+fn), "f1": ratio(2*tp, 2*tp+fp+fn)}


def evaluate(manifest, golden, prediction):
    groups = defaultdict(Counter)
    per_photo = []
    for photo_id, entry in manifest.items():
        model_row = prediction[photo_id]
        truth = [corners(box) for box in golden[photo_id]["boxes"]]
        predicted = [corners(box) for box in model_row["boxes"]]
        error = model_row.get("error")
        group = entry.get("group") or entry.get("source_group") or "unassigned"
        detail = Counter(
            photos=1, seconds=model_row.get("seconds", 0), errors=int(error is not None),
            negatives=int(not truth), negative_errors=int(not truth and error is not None),
            negative_photos_with_fp=int(not truth and bool(predicted)),
            negative_fp_boxes=len(predicted) if not truth else 0,
        )
        for threshold in (0.50, 0.75):
            detail.update({f"{threshold:.2f}:{name}": x for name, x in counts(truth, predicted, threshold).items()})
        groups["all"].update(detail)
        if group != "all":
            groups[group].update(detail)
        per_photo.append({"photo_id": photo_id, "group": group, "error": error, **detail})
    summary = {}
    for group, count in groups.items():
        summary[group] = {key: val for key, val in count.items() if ":" not in key}
        summary[group]["negative_fp_rate"] = ratio(count["negative_photos_with_fp"], count["negatives"])
        for threshold in ("0.50", "0.75"):
            summary[group][f"iou_{threshold}"] = metrics({
                key: count[f"{threshold}:{key}"] for key in ("tp", "fp", "fn")
            })
    return {"groups": summary, "photos": per_photo}


def prepare_submission(predictions, destination):
    rows = []
    for photo_id, row in predictions.items():
        if row.get("error") is not None:
            raise ValueError(f"unresolved processing error on photo {photo_id}")
        rows.append({"photo_id": photo_id,
                     "boxes": [{key: box[key] for key in FIELDS} for box in row["boxes"]],
                     "error": None})
    jsonl(destination, rows)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--golden", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    submit = commands.add_parser("submission")
    submit.add_argument("--predictions", type=Path, required=True)
    submit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions = read_index(args.predictions)
    if args.command == "submission":
        prepare_submission(predictions, args.output)
        print(f"Saved {len(predictions)} predictions")
    else:
        result = evaluate(read_index(args.manifest), read_index(args.golden), predictions)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result["groups"]["all"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
