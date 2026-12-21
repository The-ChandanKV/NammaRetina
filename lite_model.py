"""Memory-light inference and exact Grad-CAM for the exported retinal classifier."""

from pathlib import Path
import json

import numpy as np


def class_attention(features, probabilities, target_class, head):
    """Differentiate the exported BN/SiLU/pooling/dense/softmax classifier head."""
    features = np.asarray(features, dtype=np.float32)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    z = features * head["bn_scale"] + head["bn_offset"]
    sigmoid = 1.0 / (1.0 + np.exp(-np.clip(z, -80.0, 80.0)))
    pooled = (z * sigmoid).mean(axis=(1, 2))
    hidden = pooled @ head["dense_kernel"] + head["dense_bias"]

    # Derivative of the selected softmax score, then the ReLU dense layer.
    logits_gradient = -probabilities * probabilities[:, target_class:target_class + 1]
    logits_gradient[:, target_class] += probabilities[:, target_class]
    hidden_gradient = (logits_gradient @ head["output_kernel"].T) * (hidden > 0)
    pooled_gradient = hidden_gradient @ head["dense_kernel"].T
    spatial_size = features.shape[1] * features.shape[2]
    gradient = (pooled_gradient[:, None, None, :] / spatial_size * head["bn_scale"] *
                sigmoid * (1.0 + z * (1.0 - sigmoid)))

    weights = gradient.mean(axis=(1, 2))
    cam = np.maximum(np.sum(weights[:, None, None, :] * features, axis=-1), 0.0)
    maximum = cam.max(axis=(1, 2), keepdims=True)
    return np.divide(cam, maximum, out=np.zeros_like(cam), where=maximum > 0)


class LiteModel:
    """Single-image LiteRT interpreter sharing the original model's class contract."""

    def __init__(self, model_path, expected_sha256):
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        from model_loader import file_sha256

        path = Path(model_path)
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        head_path = path.with_suffix(".npz")
        if (not expected_sha256 or manifest["source_sha256"] != expected_sha256
                or manifest["model_sha256"] != file_sha256(path)
                or manifest["head_sha256"] != file_sha256(head_path)):
            raise ValueError("LiteRT artifacts do not match the configured trained model")
        self.source_sha256 = manifest["source_sha256"]
        self.layer_name = manifest["gradcam_layer"]
        self.input_shape = (None, 224, 224, 3)
        self.output_shape = (None, 5)
        with np.load(head_path, allow_pickle=False) as archive:
            self.head = {name: archive[name] for name in archive.files}
        options = {"model_path": str(path), "num_threads": 1}
        if manifest.get("disable_delegate"):
            options["experimental_op_resolver_type"] = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        self.interpreter = Interpreter(**options)
        self.interpreter.allocate_tensors()
        self.input, = self.interpreter.get_input_details()
        if tuple(self.input["shape"]) != (1, 224, 224, 3) or self.input["dtype"] != np.float32:
            raise ValueError("Unexpected LiteRT retinal model input")
        outputs = self.interpreter.get_output_details()
        self.probability_output, = [item for item in outputs if tuple(item["shape"]) == (1, 5)]
        self.feature_output, = [item for item in outputs if len(item["shape"]) == 4]

    def run(self, image):
        self.interpreter.set_tensor(self.input["index"], np.asarray(image, dtype=np.float32))
        self.interpreter.invoke()
        return {"probabilities": self.interpreter.get_tensor(self.probability_output["index"]),
                "feature_maps": self.interpreter.get_tensor(self.feature_output["index"])}

    def __call__(self, batch, training=False):
        return np.concatenate([
            self.run(image=np.asarray(image[None], dtype=np.float32))["probabilities"]
            for image in batch
        ], axis=0)

    def attention(self, image, target_class, layer_name):
        if layer_name != self.layer_name:
            raise ValueError(f"The exported Grad-CAM layer is {self.layer_name}")
        result = self.run(image=np.asarray(image, dtype=np.float32))
        return class_attention(result["feature_maps"], result["probabilities"],
                               target_class, self.head)[0]
