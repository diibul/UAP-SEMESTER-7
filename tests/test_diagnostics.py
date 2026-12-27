import csv
import tempfile
import unittest
from pathlib import Path

from app.diagnostics import (
    agreement,
    build_diagnostics,
    class_metrics,
    confusion_matrix,
    histogram,
    load_records,
)


def record(identifier, true, first, first_conf, second, second_conf):
    return {
        "id": identifier,
        "true": true,
        "thumb": False,
        "mobilenet_v2": {"pred": first, "conf": first_conf},
        "resnet50": {"pred": second, "conf": second_conf},
    }


RECORDS = (
    [record(f"c{i}.jpg", "Cargo", "Cargo", 0.95, "Cargo", 0.9) for i in range(5)]
    + [record("c5.jpg", "Cargo", "Tankers", 0.7, "Cargo", 0.8)]
    + [record(f"t{i}.jpg", "Tankers", "Tankers", 0.85, "Tankers", 0.9) for i in range(3)]
    + [record("t3.jpg", "Tankers", "Cargo", 0.6, "Cargo", 0.65)]
)


class DiagnosticsTest(unittest.TestCase):
    def test_confusion_matrix_counts(self):
        matrix = confusion_matrix(RECORDS, "mobilenet_v2")
        self.assertEqual(matrix[0][0], 5)
        self.assertEqual(matrix[0][4], 1)
        self.assertEqual(matrix[4][4], 3)
        self.assertEqual(matrix[4][0], 1)
        self.assertEqual(sum(map(sum, matrix)), len(RECORDS))

    def test_class_metrics_match_hand_calculation(self):
        rows = class_metrics(confusion_matrix(RECORDS, "mobilenet_v2"))
        cargo = rows[0]
        self.assertAlmostEqual(cargo["precision"], 5 / 6)
        self.assertAlmostEqual(cargo["recall"], 5 / 6)
        self.assertEqual(cargo["support"], 6)
        self.assertEqual(cargo["errors"], 1)

    def test_absent_class_is_unavailable_not_zero(self):
        rows = class_metrics(confusion_matrix(RECORDS, "mobilenet_v2"))
        military = rows[1]
        self.assertIsNone(military["precision"])
        self.assertIsNone(military["recall"])
        self.assertIsNone(military["f1"])

    def test_macro_f1_ignores_unavailable_classes(self):
        data = build_diagnostics(RECORDS)["models"]["mobilenet_v2"]
        self.assertAlmostEqual(data["macro_f1"], (5 / 6 + 3 / 4) / 2)
        self.assertEqual(data["errors"], 2)
        self.assertAlmostEqual(data["error_rate"], 2 / len(RECORDS))

    def test_histogram_puts_full_confidence_in_last_bin(self):
        counts = histogram([0.0, 0.05, 0.95, 1.0])
        self.assertEqual(counts[0], 2)
        self.assertEqual(counts[9], 2)
        self.assertEqual(sum(counts), 4)

    def test_agreement_categories_cover_every_record(self):
        result = agreement(RECORDS)
        total = sum(result[key] for key in (
            "both_correct", "only_first_correct", "only_second_correct",
            "both_wrong_same_class", "both_wrong_different_class"))
        self.assertEqual(total, len(RECORDS))
        self.assertEqual(result["both_wrong_same_class"], 1)
        self.assertEqual(result["only_second_correct"], 1)

    def test_missing_file_returns_none(self):
        self.assertIsNone(load_records("/does/not/exist.csv", "/does/not/exist"))

    def test_unknown_class_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "records.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image", "true", "mobilenet_v2_pred", "mobilenet_v2_conf", "resnet50_pred", "resnet50_conf"])
                writer.writerow(["1.jpg", "Boat", "Cargo", 0.9, "Cargo", 0.9])
            with self.assertRaises(ValueError):
                load_records(path, folder)


if __name__ == "__main__":
    unittest.main()
