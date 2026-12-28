"""Score a single COCO POPE split. Join by ID before computing binary F1."""
import argparse
import json
import re
from pathlib import Path


def read_rows(path):
    rows = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["question_id"]
            if type(key) is not int or key in rows:
                raise ValueError(f"{path}: invalid or repeated question_id {key!r}")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: empty input")
    return rows


def score(labels, predictions):
    if not labels or labels.keys() != predictions.keys():
        raise ValueError("Missing or unexpected POPE question IDs")
    tp = tn = fp = fn = 0
    for key, item in labels.items():
        row = predictions[key]
        if (row["image"], row["question"]) != (item["image"], item["text"]):
            raise ValueError(f"Image or question mismatch for ID {key}")
        label = item["label"].strip().lower()
        match = re.match(r"\s*(yes|no)\b", row["answer"], re.I)
        if label not in ("yes", "no") or not match:
            raise ValueError(f"Expected a yes/no label and response for ID {key}")
        positive = match[1].lower() == "yes"
        if label == "yes":
            tp += positive
            fn += not positive
        else:
            fp += positive
            tn += not positive
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": (tp + tn) / len(labels),
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "Recall": tp / (tp + fn) if tp + fn else 0.0,
        "F1 score": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "Yes ratio": (tp + fp) / len(labels),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pope_split", choices=("random", "popular", "adversarial"), default="random")
    parser.add_argument("--pope_result_path", type=Path, default=Path("evaluate/pope/result"))
    args = parser.parse_args()
    labels = read_rows(f"dataset/pope/coco_pope_{args.pope_split}.json")
    predictions = read_rows(args.pope_result_path / f"{args.pope_split}.jsonl")
    metrics = score(labels, predictions)
    print(args.pope_split, len(labels))
    for name, value in metrics.items():
        print(f"{name}: {value}")
