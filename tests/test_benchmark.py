import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from skimage import data

import config
from scan_quality import quality_issue
from training.eyepacs_highres import inventory


class BenchmarkTests(unittest.TestCase):
    def test_published_counts_and_digest(self):
        directory = Path(__file__).resolve().parents[1] / "evaluation_runs/idrid_litert_9e7afafd"
        metrics = json.loads((directory / "metrics.json").read_text())
        self.assertEqual(metrics["model"]["sha256"], config.PRODUCTION_MODEL_SHA256)
        with (directory / "predictions.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 103)
        self.assertEqual(len({r["public_id"] for r in rows}), 103)
        matrix = np.zeros((5, 5), dtype=int)
        for row in rows:
            scores = np.array([float(row[f"p{i}"]) for i in range(5)])
            self.assertAlmostEqual(scores.sum(), 1, places=5)
            self.assertEqual(scores.argmax(), int(row["prediction"]))
            matrix[int(row["label"]), scores.argmax()] += 1
        self.assertEqual(matrix.tolist(), metrics["five_class"]["confusion_matrix"])
        self.assertAlmostEqual(matrix.trace() / len(rows), metrics["five_class"]["accuracy"])
        self.assertEqual(metrics["quality"]["flagged"], sum(r["quality_flag"] == "True" for r in rows))

    def test_incomplete_eyepacs_refused(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "trainLabels.csv").write_text("image,level\n1_left,1\n")
            with self.assertRaisesRegex(ValueError, "35,126"):
                inventory(Path(d))

    def test_gate_on_portrait_and_retinal_fixtures(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "scan.png")
            def check(image):
                self.assertTrue(cv2.imwrite(path, image))
                return quality_issue(path)
            self.assertIsNotNone(check(data.astronaut()[:, :, ::-1]))
            self.assertIsNotNone(check(np.zeros((512, 512, 3), np.uint8)))
            self.assertIsNotNone(check(np.full((512, 512, 3), 255, np.uint8)))
            # Bundled public retinal example. No network or patient record.
            retina = data.retina()[:, :, ::-1]
            self.assertIsNone(check(retina))
            blurred = cv2.GaussianBlur(cv2.resize(retina, (512, 512)), (61, 61), 12)
            self.assertIsNotNone(check(blurred))
