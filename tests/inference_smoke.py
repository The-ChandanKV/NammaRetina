"""Run the actual Linux inference path with a reproducible, non-patient input."""
from pathlib import Path
import tempfile

import cv2
import numpy as np

import config
from gradcam import generate_gradcam, attention_path_for_heatmap
from model_loader import load_model, model_fingerprint, predict_severity


def main():
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "probe.png")
        pixels = np.random.default_rng(1).integers(0, 60, (384, 384, 3), dtype=np.uint8)
        cv2.circle(pixels, (192, 192), 176, (40, 90, 178), -1)
        for radius in range(8, 180, 7):
            cv2.circle(pixels, (192, 192), radius, (60, 130, 220), 2)
        if not cv2.imwrite(path, pixels):
            raise RuntimeError("Could not create smoke input")
        result = predict_severity(path)
        if not result["model_used"] or model_fingerprint() != config.PRODUCTION_MODEL_SHA256:
            raise RuntimeError("The reviewed clinical model did not load")
        overlay = generate_gradcam(load_model(), path, result["severity"], directory)
        if not overlay or cv2.imread(overlay).shape != pixels.shape:
            raise RuntimeError("Grad-CAM failed")
        attention = cv2.imread(str(attention_path_for_heatmap(overlay)), cv2.IMREAD_GRAYSCALE)
        if attention is None or not attention.any():
            raise RuntimeError("No Grad-CAM signal for the reference pattern")
        print("Verified real model inference and Grad-CAM in the Linux runtime.")


if __name__ == "__main__":
    main()
