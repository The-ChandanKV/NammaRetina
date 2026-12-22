"""Convert the checksum-verified Keras model and validate LiteRT inference at build time."""

import json
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

import config
from lite_model import LiteModel, class_attention
from model_loader import ensure_model_file, file_sha256


def export(output):
    if config.MODEL_SHA256 != config.PRODUCTION_MODEL_SHA256:
        raise ValueError("MODEL_SHA256 must match the reviewed production pin in config.py")
    mounted = Path("/weights") / config.MODEL_NAME
    source_path = mounted if mounted.is_file() else Path(config.MODEL_PATH)
    if not config.MODEL_URL and not source_path.is_file():
        print("WARNING: redirect-only image. Clinical startup requires MODEL_URL or a weights build context.", flush=True)
        return
    source = ensure_model_file(source_path)
    model = tf.keras.models.load_model(str(source), compile=False)
    if model.input_shape != (None, 224, 224, 3) or model.output_shape != (None, 5):
        raise ValueError("The model does not match the retinal classifier contract")
    conv = model.get_layer(config.GRADCAM_LAYER_NAME)
    bn = model.get_layer("top_bn")
    activation = model.get_layer("top_activation")
    classifier = model.get_layer("dr_classifier")
    dense, dropout, output_layer = classifier.layers
    if (activation.get_config()["activation"] not in {"silu", "swish"}
            or dense.get_config()["activation"] != "relu"
            or output_layer.get_config()["activation"] != "softmax"
            or dropout.__class__.__name__ != "Dropout"):
        raise ValueError("The model has an unsupported Grad-CAM classifier head")

    gamma, beta, mean, variance = bn.get_weights()
    scale = gamma / np.sqrt(variance + bn.epsilon)
    kernel, bias = dense.get_weights()
    output_kernel, _ = output_layer.get_weights()
    head = {"bn_scale": scale, "bn_offset": beta - mean * scale,
            "dense_kernel": kernel, "dense_bias": bias, "output_kernel": output_kernel}

    probability_tensor, = tf.nest.flatten(model.output)
    combined = tf.keras.Model(model.input, [probability_tensor, conv.output])

    @tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32, name="image")])
    def serve(image):
        probabilities, feature_maps = combined(image, training=False)
        return {"probabilities": probabilities, "feature_maps": feature_maps}

    output.parent.mkdir(parents=True, exist_ok=True)
    # Freeze all weights before conversion. The inference-only artifact must
    # contain constants rather than resource variables needing initialization.
    frozen = convert_variables_to_constants_v2(serve.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    output.write_bytes(converter.convert())

    np.savez(output.with_suffix(".npz"), **head)
    manifest = {"source_sha256": file_sha256(source), "model_sha256": file_sha256(output),
                "head_sha256": file_sha256(output.with_suffix(".npz")),
                "gradcam_layer": config.GRADCAM_LAYER_NAME}
    output.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
    feature_model = tf.keras.Model(model.input, conv.output)
    classifier_head = tf.keras.Model(conv.output, probability_tensor)
    rng = np.random.default_rng(42)
    sample = rng.uniform(-1, 1, size=(1, 224, 224, 3)).astype(np.float32)
    reference = np.asarray(tf.nest.flatten(model(sample, training=False))[0])
    lite = LiteModel(output, config.MODEL_SHA256)
    try:
        np.testing.assert_allclose(lite(sample), reference, rtol=1e-3, atol=1e-4)
    except AssertionError:
        # Some CPU delegates differ on certain fused graphs. Only publish a
        # configuration that has passed the original-model comparison.
        manifest["disable_delegate"] = True
        output.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
        lite = LiteModel(output, config.MODEL_SHA256)
    np.testing.assert_allclose(lite(sample), reference, rtol=1e-3, atol=1e-4)
    features = feature_model(sample, training=False)
    for target in range(5):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(features)
            probabilities = classifier_head(features, training=False)
            score = probabilities[:, target]
        gradients = tape.gradient(score, features)
        weights = tf.reduce_mean(gradients, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(weights[:, None, None, :] * features, axis=-1))
        cam = tf.math.divide_no_nan(cam, tf.reduce_max(cam, axis=(1, 2), keepdims=True)).numpy()
        np.testing.assert_allclose(class_attention(features, probabilities, target, head), cam,
                                   rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(lite.attention(sample, target, config.GRADCAM_LAYER_NAME), cam[0],
                                   rtol=0.03, atol=0.025)
    print("Verified LiteRT probabilities and all five Grad-CAM classes against the original model.", flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
