"""Run the actual Linux inference path with a reproducible, non-patient input."""
from pathlib import Path
import tempfile

import cv2
import numpy as np

import config
from gradcam import generate_gradcam
from model_loader import load_model, model_fingerprint, predict_severity


def main():
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "probe.png")
        pixels = np.random.default_rng(42).integers(0, 255, (384, 384, 3), dtype=np.uint8)
        if not cv2.imwrite(path, pixels):
            raise RuntimeError("Could not create smoke input")
        result = predict_severity(path)
        if not result["model_used"] or model_fingerprint() != config.PRODUCTION_MODEL_SHA256:
            raise RuntimeError("The reviewed clinical model did not load")
        overlay = generate_gradcam(load_model(), path, result["severity"], directory)
        if not overlay or cv2.imread(overlay).shape != pixels.shape:
            raise RuntimeError("Grad-CAM failed")
        print("Verified real model inference and Grad-CAM in the Linux runtime.")


if __name__ == "__main__":
    main()
