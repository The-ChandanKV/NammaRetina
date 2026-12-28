"""Calibrated retinal grading with two mirrored views of one scan."""
import hashlib
import json
from pathlib import Path
from tempfile import gettempdir

import numpy as np

SOURCE = "1155c1b973d58fc61585f838dfb7bd44d733457ce13f388b0af2b2a96bbdb391"
DIGEST = "dd9028ff2a8945f964b4335fb163ca43a1e9c1eb3c3f161afedbd0ba55307fc4"
SIZE = 448


def bundle():
    # Only the authenticated server can read the private artifact. Cache on
    # ephemeral disk. Verify the cached file again before deserializing it.
    from database import _get_sb
    path = Path(gettempdir()) / ("nr-" + DIGEST + ".npz")
    if not path.exists():
        raw = _get_sb().storage.from_("reports").download("research/" + DIGEST + ".npz")
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Research bundle checksum mismatch")
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(raw)
        Path(f.name).replace(path)
    return path


def softmax(x):
    ex = np.exp(x - x.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def calibrate(raw, params):
    """Return the hierarchical decision, smooth class scores and log-score Jacobian."""
    p = np.clip(raw.astype(float), 1e-6, 1-1e-6)
    logs = np.log(p[1:])
    x = np.r_[np.log(p[0]/(1-p[0])), logs-logs.mean()]
    groups = []
    gradients = []
    for key in ("gate", "lower", "upper"):
        w = np.array(params[key]["coef"])
        logits = w @ x + params[key]["intercept"]
        if len(logits) == 1:
            w = np.vstack([np.zeros_like(w), w])
            logits = np.r_[0., logits]
        q = softmax(logits)
        groups.append(q)
        gradients.append(w - q @ w)
    gate, low, high = groups
    # The decision is hierarchical. The largest joint score can be in the
    # other group, so never use joint.argmax() to assign the grade.
    grade = int(3 + high.argmax() if gate[1] >= params["threshold"] else low.argmax())
    scores = np.r_[gate[0]*low, gate[1]*high]
    g, l, h = gradients
    jac = np.vstack([g[0]+l, g[1]+h])
    jac[:, 1:] -= jac[:, 1:].mean(1, keepdims=True)
    jac /= p
    jac[:, 0] /= 1-p[0]
    jac[:, (raw < 1e-6) | (raw > 1-1e-6)] = 0
    return grade, scores, jac, float(gate[1])


class ResearchModel:
    input_shape = (None, SIZE, SIZE, 3)
    source_sha256 = DIGEST

    def __init__(self, path):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != DIGEST:
                raise ValueError("Unexpected research model")
        from ai_edge_litert.interpreter import Interpreter
        with np.load(path, allow_pickle=False) as z:
            self.params = json.loads(str(z["calibration"]))
            if self.params["sha256"] != SOURCE:
                raise ValueError("Unexpected calibration")
            self.head = {key:z[key] for key in ("scale","offset","w","b","u","v","a","c")}
            self.engine = Interpreter(model_content=z["net"].tobytes(), num_threads=1)
        self.engine.allocate_tensors()
        self.input, = self.engine.get_input_details()
        self.output, = self.engine.get_output_details()

    def forward(self, rgb):
        maps = []
        for view in (rgb, rgb[:, ::-1]):
            self.engine.set_tensor(self.input["index"], np.ascontiguousarray(view[None], np.float32))
            self.engine.invoke()
            maps.append(self.engine.get_tensor(self.output["index"])[0])
        features = np.stack(maps)
        h = self.head
        z = features*h["scale"] + h["offset"]
        s = sigmoid(z)
        pooled = (z*s).mean((1,2))
        hidden = np.maximum(0, pooled @ h["w"] + h["b"])
        grades = softmax(hidden @ h["u"] + h["v"])
        gate = sigmoid(pooled @ h["a"] + h["c"])
        raw = np.column_stack([gate, grades]).mean(0)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite classifier outputs")
        return raw, (features, z, s, hidden, grades, gate)

    def classify(self, image):
        raw, _ = self.forward(image)
        grade, scores, _, _ = calibrate(raw, self.params)
        return grade, scores[None]

    def attention(self, batch, target_class, layer_name):
        if layer_name != "top_conv":
            raise ValueError("Expected top_conv")
        return self.explain(batch[0], target_class)[2]

    def __call__(self, batch, training=False):
        return np.stack([calibrate(self.forward(x)[0], self.params)[1] for x in batch])

    def explain(self, rgb, target=None):
        raw, (features,z,s,hidden,grades,gate) = self.forward(rgb)
        grade, scores, jac, advanced = calibrate(raw, self.params)
        # Backpropagate the chosen joint score through BOTH views and both
        # classifier heads. A common positive factor cancels on normalizing.
        d = jac[grade if target is None else target]
        h = self.head
        logits = grades*(d[1:] - grades @ d[1:,None])
        pooled = ((logits @ h["u"].T)*(hidden>0)) @ h["w"].T
        pooled += (d[0]*gate*(1-gate)) @ h["a"].T
        weights = pooled*h["scale"]*(s*(1+z*(1-s))).mean((1,2))
        cam = np.maximum(0, np.einsum("nhwc,nc->nhw", features, weights))
        aligned = cam[0]+cam[1,:,::-1]
        if not np.isfinite(aligned).all() or aligned.max() <= 0:
            raise ValueError("No positive Grad-CAM response")
        return grade, advanced, (aligned/aligned.max()).astype(np.float32)
