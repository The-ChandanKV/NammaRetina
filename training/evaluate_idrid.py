"""Reproduce the complete IDRiD grading test benchmark with the production export."""
import argparse
import csv
from collections import Counter
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

import config
from model_loader import file_sha256, model_fingerprint, predict_severity
from model_evaluation import evaluate_predictions
from scan_quality import quality_issue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not config.MODEL_LITE_PATH or config.MODEL_SHA256 != config.PRODUCTION_MODEL_SHA256:
        parser.error("Set MODEL_LITE_PATH to the production export")
    if file_sha256(args.archive) != "8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c":
        parser.error("Expected the original IDRiD B. Disease Grading.zip from Zenodo 17219542")
    cv2.setNumThreads(1)
    rows = []
    base = "B. Disease Grading/"
    with ZipFile(args.archive) as data, tempfile.TemporaryDirectory() as tmp:
        raw = data.read(base + "2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv")
        labels = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        expected = {f"IDRiD_{i:03}" for i in range(1, 104)}
        if len(labels) != 103 or {r["Image name"] for r in labels} != expected:
            raise ValueError("Incomplete or duplicate IDRiD test labels")
        scan = Path(tmp) / "scan.png"
        for item in labels:
            name = item["Image name"]
            with Image.open(io.BytesIO(data.read(base + "1. Original Images/b. Testing Set/" + name + ".jpg"))) as src:
                ImageOps.exif_transpose(src).convert("RGB").save(scan, compress_level=0)
            issue = quality_issue(scan)
            # Score even rejected examples offline to prevent selection bias.
            result = predict_severity(str(scan))
            if not result["model_used"] or model_fingerprint() != config.PRODUCTION_MODEL_SHA256:
                raise RuntimeError("Unverified classifier")
            rows.append((name, int(item["Retinopathy grade"]), result["severity"], bool(issue),
                         *result["probabilities"]))
            if len(rows) % 10 == 0:
                print(len(rows), "of 103", flush=True)
    metrics = evaluate_predictions(np.array([r[1] for r in rows]), np.array([r[4:] for r in rows]),
                                   dataset_name="IDRiD", split_name="Disease Grading / Testing Set",
                                   model_checkpoint="EfficientNetB0 / LiteRT / 224 px",
                                   model_sha256=model_fingerprint())
    metrics["model"]["lite_sha256"] = file_sha256(Path(config.MODEL_LITE_PATH))
    metrics["dataset"].update(source="Porwal et al., IDRiD (2018), CC BY 4.0",
                              url="https://doi.org/10.5281/zenodo.17219542",
                              archive_sha256=file_sha256(args.archive))
    metrics["quality"] = {"flagged": sum(r[3] for r in rows),
                          "flagged_by_grade": dict(Counter(r[1] for r in rows if r[3]))}
    metrics["external_validation"] = {
        "status": "benchmark",
        "message": "IDRiD test benchmark. Training overlap is unverified.",
        "note": "All 103 images were scored offline, including quality flags. Five were previously used for website checks. The original training manifest is unavailable. This is not independent clinical validation."}
    metrics["limitations"] = ["Image-level bootstrap only. No patient identifiers were available.",
                              "Results describe the classifier before intake filtering.",
                              metrics["external_validation"]["note"]]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["public_id", "label", "prediction", "quality_flag", "p0", "p1", "p2", "p3", "p4"])
        writer.writerows(rows)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(metrics["five_class"]["confusion_matrix"], metrics["quality"])


if __name__ == "__main__":
    main()
