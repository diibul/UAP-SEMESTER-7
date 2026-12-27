import csv
from pathlib import Path

from .inference import CLASS_NAMES

MODELS = ("mobilenet_v2", "resnet50")
HIGH_CONFIDENCE = 0.9
HISTOGRAM_BINS = 10


def load_records(csv_path, thumbnail_dir):
    path = Path(csv_path)
    if not path.is_file():
        return None

    folder = Path(thumbnail_dir)
    thumbnails = {item.stem for item in folder.glob("*.jpg")} if folder.is_dir() else set()
    known = set(CLASS_NAMES)
    records = []

    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record = {
                "id": row["image"],
                "true": row["true"],
                "thumb": Path(row["image"]).stem in thumbnails,
            }
            for model in MODELS:
                record[model] = {"pred": row[f"{model}_pred"], "conf": float(row[f"{model}_conf"])}
            labels = {record["true"], *(record[model]["pred"] for model in MODELS)}
            if not labels <= known:
                raise ValueError(f"Unknown class label in record {record['id']}")
            records.append(record)

    return records or None


def confusion_matrix(records, model):
    index = {name: position for position, name in enumerate(CLASS_NAMES)}
    matrix = [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES]
    for record in records:
        matrix[index[record["true"]]][index[record[model]["pred"]]] += 1
    return matrix


def class_metrics(matrix):
    rows = []
    for position, name in enumerate(CLASS_NAMES):
        true_positive = matrix[position][position]
        support = sum(matrix[position])
        predicted = sum(row[position] for row in matrix)
        precision = true_positive / predicted if predicted else None
        recall = true_positive / support if support else None

        if precision is None or recall is None:
            f1 = None
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        rows.append({
            "class": name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "errors": support - true_positive,
            "predicted": predicted,
        })
    return rows


def histogram(values):
    counts = [0] * HISTOGRAM_BINS
    for value in values:
        counts[min(int(value * HISTOGRAM_BINS), HISTOGRAM_BINS - 1)] += 1
    return counts


def model_diagnostics(records, model):
    matrix = confusion_matrix(records, model)
    total = len(records)
    correct = sum(matrix[i][i] for i in range(len(CLASS_NAMES)))
    errors = total - correct
    classes = class_metrics(matrix)

    f1_values = [row["f1"] for row in classes if row["f1"] is not None]
    precision_values = [row["precision"] for row in classes if row["precision"] is not None]
    recall_values = [row["recall"] for row in classes if row["recall"] is not None]

    pairs = [
        {"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j], "count": matrix[i][j]}
        for i in range(len(CLASS_NAMES))
        for j in range(len(CLASS_NAMES))
        if i != j and matrix[i][j] > 0
    ]
    pairs.sort(key=lambda pair: (-pair["count"], pair["true"], pair["predicted"]))

    right = [r[model]["conf"] for r in records if r[model]["pred"] == r["true"]]
    wrong = [r[model]["conf"] for r in records if r[model]["pred"] != r["true"]]
    confident_wrong = sum(1 for value in wrong if value >= HIGH_CONFIDENCE)

    return {
        "total": total,
        "correct": correct,
        "errors": errors,
        "accuracy": correct / total,
        "error_rate": errors / total,
        "macro_precision": sum(precision_values) / len(precision_values) if precision_values else None,
        "macro_recall": sum(recall_values) / len(recall_values) if recall_values else None,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else None,
        "matrix": matrix,
        "classes": classes,
        "pairs": pairs,
        "confidence": {
            "bins": HISTOGRAM_BINS,
            "correct": histogram(right),
            "incorrect": histogram(wrong),
            "mean_correct": sum(right) / len(right) if right else None,
            "mean_incorrect": sum(wrong) / len(wrong) if wrong else None,
            "confident_errors": confident_wrong,
            "confident_error_share": confident_wrong / len(wrong) if wrong else None,
            "threshold": HIGH_CONFIDENCE,
        },
    }


def agreement(records):
    first, second = MODELS
    result = {
        "both_correct": 0,
        "only_first_correct": 0,
        "only_second_correct": 0,
        "both_wrong_same_class": 0,
        "both_wrong_different_class": 0,
    }
    for record in records:
        first_ok = record[first]["pred"] == record["true"]
        second_ok = record[second]["pred"] == record["true"]
        if first_ok and second_ok:
            result["both_correct"] += 1
        elif first_ok:
            result["only_first_correct"] += 1
        elif second_ok:
            result["only_second_correct"] += 1
        elif record[first]["pred"] == record[second]["pred"]:
            result["both_wrong_same_class"] += 1
        else:
            result["both_wrong_different_class"] += 1
    result["total"] = len(records)
    result["models"] = list(MODELS)
    return result


def observations(diagnostics):
    notes = []
    for model, data in diagnostics["models"].items():
        scored = [row for row in data["classes"] if row["f1"] is not None]
        weakest = min(scored, key=lambda row: row["f1"])
        notes.append({
            "model": model,
            "weakest_class": f"{weakest['class']} has the lowest F1-score ({weakest['f1']:.3f}).",
        })
        if data["pairs"]:
            top = data["pairs"][0]
            share = top["count"] / data["errors"] if data["errors"] else 0
            notes[-1]["top_confusion"] = (
                f"The most frequent confusion is {top['true']} predicted as {top['predicted']}: "
                f"{top['count']} images, {share:.1%} of all errors."
            )
        confidence = data["confidence"]
        if confidence["confident_error_share"] is not None:
            notes[-1]["confidence"] = (
                f"{confidence['confident_errors']} of {data['errors']} errors "
                f"({confidence['confident_error_share']:.1%}) were made with confidence of "
                f"{confidence['threshold']:.0%} or higher."
            )

    shared = diagnostics["agreement"]
    both_wrong = shared["both_wrong_same_class"] + shared["both_wrong_different_class"]
    return {
        "per_model": notes,
        "shared": (
            f"{both_wrong} of {shared['total']} images ({both_wrong / shared['total']:.1%}) "
            f"were misclassified by both models, and {shared['both_wrong_same_class']} of them "
            "received the same wrong class from both."
        ),
    }


def build_diagnostics(records):
    diagnostics = {
        "total": len(records),
        "classes": CLASS_NAMES,
        "models": {model: model_diagnostics(records, model) for model in MODELS},
        "agreement": agreement(records),
    }
    diagnostics["observations"] = observations(diagnostics)
    return diagnostics
