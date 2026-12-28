"""
NammaRetina - Grad-CAM Heatmap Generator
Generates Grad-CAM visualisations for the EfficientNetB0 DR model.
Returns None when a genuine model explanation is unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from config import GRADCAM_LAYER_NAME, GRADCAM_COLORMAP, IMG_SIZE

logger = logging.getLogger(__name__)


def attention_path_for_heatmap(path):
    path = Path(path)
    return path.with_name(path.stem + "_attention.png")


def project_attention(heatmap, original):
    """Undo the classifier crop/resize so attention and original pixels align."""
    from retinal_preprocessing import retina_bounds
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2 or not heatmap.size or not np.isfinite(heatmap).all():
        raise ValueError("Grad-CAM returned an invalid scalar map")
    x, y, width, height = retina_bounds(original)
    attention = np.zeros(original.shape[:2], dtype=np.float32)
    cv2.resize(np.clip(heatmap, 0, 1), (width, height),
               dst=attention[y:y + height, x:x + width])
    return attention


def _apply_colormap(heatmap_gray: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """Convert a single-channel float32 heatmap [0,1] to a BGR colour-mapped image."""
    cmap_lookup = {
        "jet": cv2.COLORMAP_JET,
        "hot": cv2.COLORMAP_HOT,
        "inferno": cv2.COLORMAP_INFERNO,
        "viridis": cv2.COLORMAP_VIRIDIS,
    }
    cmap_id = cmap_lookup.get(colormap.lower(), cv2.COLORMAP_JET)
    heatmap_uint8 = np.uint8(255 * heatmap_gray)
    return cv2.applyColorMap(heatmap_uint8, cmap_id)


def generate_gradcam(
    model,
    image_path: str,
    predicted_class: int,
    save_dir: str,
    layer_name: str | None = None,
) -> str | None:
    """Generate and save a Grad-CAM heatmap overlay.

    Parameters
    ----------
    model : keras.Model or None
        The loaded Keras model. If None, Grad-CAM is unavailable.
    image_path : str
        Path to the original retinal image.
    predicted_class : int
        The predicted DR severity class index (0-4).
    save_dir : str
        Directory to save the heatmap image.
    layer_name : str, optional
        Target convolutional layer name for Grad-CAM.
        Defaults to ``config.GRADCAM_LAYER_NAME``.

    Returns
    -------
    str
        Absolute path to the saved heatmap PNG.
    """
    if layer_name is None:
        layer_name = GRADCAM_LAYER_NAME

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    img_stem = Path(image_path).stem
    heatmap_filename = f"{img_stem}_gradcam.png"
    output_path = save_path / heatmap_filename

    if model is not None:
        try:
            heatmap = _compute_gradcam(model, image_path, predicted_class, layer_name)
        except Exception as exc:
            logger.warning("Grad-CAM computation unavailable: %s", exc)
            return None
    else:
        logger.info("No model available — Grad-CAM is unavailable.")
        return None

    # Release the inference decode before loading the full-size overlay.
    original = cv2.imread(image_path)
    if original is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    heatmap = project_attention(heatmap, original)
    # Blend in strips, reusing the decoded pixels. Keep a one-byte scalar map.
    overlay = original
    scalar = np.empty(heatmap.shape, dtype=np.uint8)
    for start in range(0, original.shape[0], 128):
        rows = slice(start, start + 128)
        alpha = .4 * heatmap[rows, :, None]
        scalar[rows] = heatmap[rows] * 255
        coloured = _apply_colormap(heatmap[rows], GRADCAM_COLORMAP)
        overlay[rows] = np.clip(original[rows] * (1 - alpha) + coloured * alpha, 0, 255)
    del heatmap
    if not cv2.imwrite(str(attention_path_for_heatmap(output_path)), scalar):
        raise OSError("Could not save scalar Grad-CAM attention")
    if not cv2.imwrite(str(output_path), overlay):
        raise OSError("Could not save Grad-CAM overlay")
    logger.info("Heatmap saved to %s", output_path)
    return str(output_path)


def _find_conv_layer(model, layer_name: str):
    """Locate a layer by name, searching nested sub-models if needed.

    A model built with ``EfficientNetB0(input_tensor=...)`` keeps ``top_conv`` at
    the top level, so the direct lookup succeeds. But if the backbone is instead
    wrapped as a single nested sub-model layer, ``model.get_layer`` misses it;
    this falls back to scanning one level of nested sub-models. Returns the layer
    object, or ``None`` if it cannot be found anywhere.
    """
    try:
        return model.get_layer(layer_name)
    except Exception:
        pass
    for layer in getattr(model, "layers", []):
        if getattr(layer, "name", None) == layer_name:
            return layer
        if hasattr(layer, "layers"):  # nested sub-model (e.g. the EfficientNet backbone)
            try:
                return layer.get_layer(layer_name)
            except Exception:
                continue
    return None


def _compute_gradcam(
    model, image_path: str, predicted_class: int, layer_name: str
) -> np.ndarray:
    """Compute Grad-CAM heatmap using TensorFlow GradientTape.

    Returns a float32 array of shape (H, W) with values in [0, 1].
    """
    # Preprocess the image
    from model_loader import inference_lock, preprocess_image
    from research_model import ResearchModel
    img_array = preprocess_image(image_path, model.input_shape[1] if isinstance(model, ResearchModel) else IMG_SIZE)

    from lite_model import LiteModel
    if isinstance(model, (LiteModel, ResearchModel)):
        with inference_lock:
            return model.attention(img_array, predicted_class, layer_name)

    import tensorflow as tf

    # Locate the target conv layer, searching nested sub-models as a fallback.
    conv_layer = _find_conv_layer(model, layer_name)
    if conv_layer is None:
        raise ValueError(
            f"Grad-CAM layer '{layer_name}' not found in model (including nested sub-models)."
        )

    # Only the layers after the target feature map are needed for its gradient.
    # Recording the whole EfficientNet backbone retains every intermediate
    # activation and can exhaust memory on CPU-only web instances.
    with inference_lock:
        feature_model = tf.keras.Model(inputs=model.input, outputs=conv_layer.output)
        classifier_head = tf.keras.Model(inputs=conv_layer.output, outputs=model.output)
        conv_outputs = feature_model(img_array, training=False)
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(conv_outputs)
            predictions = classifier_head(conv_outputs, training=False)
            loss = predictions[:, predicted_class]
        grads = tape.gradient(loss, conv_outputs)

    # Global average pooling of gradients
    weights = tf.reduce_mean(grads, axis=(1, 2))

    # Weighted sum of feature maps
    cam = tf.reduce_sum(tf.multiply(weights[:, tf.newaxis, tf.newaxis, :], conv_outputs), axis=-1)
    cam = tf.nn.relu(cam)

    # Normalise to [0, 1]
    heatmap = cam.numpy()[0]
    if np.max(heatmap) > 0:
        heatmap = heatmap / np.max(heatmap)
    else:
        heatmap = np.zeros_like(heatmap)

    return heatmap.astype(np.float32)


def _placeholder_heatmap(image: np.ndarray) -> np.ndarray:
    """Generate a simple placeholder heatmap based on image intensity.

    Creates a centre-weighted Gaussian-like heatmap as a reasonable
    visual placeholder when the real model is unavailable.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Create a radial gradient centred on the image
    y, x = np.ogrid[:h, :w]
    cx, cy = w // 2, h // 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.float32)
    max_r = np.sqrt(cx ** 2 + cy ** 2)
    radial = 1.0 - np.clip(r / max_r, 0, 1)

    # Blend with actual image intensity for some spatial variation
    intensity = gray.astype(np.float32) / 255.0
    heatmap = 0.6 * radial + 0.4 * intensity
    heatmap = heatmap / (heatmap.max() + 1e-8)

    return heatmap.astype(np.float32)
