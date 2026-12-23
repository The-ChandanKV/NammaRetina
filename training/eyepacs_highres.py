"""Fine-tune a 384px EfficientNetB0 candidate on the full labelled EyePACS release."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

from retinal_preprocessing import prepare_retina

SIZE = 384


def inventory(root):
    """Require the original training release, never silently use the 224px derivative."""
    with (root / "trainLabels.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 35126 or len({r["image"] for r in rows}) != len(rows):
        raise ValueError("Expected all 35,126 unique EyePACS training image IDs")
    records = []
    for row in rows:
        name, label = row["image"], int(row["level"])
        if not re.fullmatch(r"[0-9]+_(left|right)", name) or label not in range(5):
            raise ValueError("Invalid EyePACS image ID or grade")
        path = root / "train" / (name + ".jpeg")
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append((str(path), label, name.split("_")[0]))
    return records


def pixel_array(path):
    raw = cv2.imread(path.decode())
    if raw is None or min(raw.shape[:2]) < SIZE:
        raise ValueError(f"Missing or low resolution image: {path}")
    image = cv2.cvtColor(prepare_retina(raw, SIZE), cv2.COLOR_BGR2RGB)
    return image.astype(np.float32) / 127.5 - 1.


def batches(tf, records, batch, training):
    paths, labels, _ = zip(*records)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        ds = ds.shuffle(len(records), seed=42)

    def prepare(path, label):
        image = tf.numpy_function(pixel_array, [path], tf.float32)
        image.set_shape((SIZE, SIZE, 3))
        if training:
            image = tf.image.random_flip_left_right(image)
        return image, tf.one_hot(label, 5)

    return ds.map(prepare, num_parallel_calls=2).batch(batch).prefetch(1)


def candidate(tf, source, alpha):
    baseline = tf.keras.models.load_model(source, compile=False)
    # 384 and 224 are both multiples of 32, preserving stride padding.
    model = tf.keras.models.clone_model(baseline, input_tensors=tf.keras.Input((SIZE, SIZE, 3)))
    model.set_weights(baseline.get_weights())
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Normalization):
            layer.finalize_state()
        layer.trainable = (layer.name.startswith(("block6", "block7", "top_", "dr_classifier"))
                           and not isinstance(layer, tf.keras.layers.BatchNormalization))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5, clipnorm=1),
                  loss=tf.keras.losses.CategoricalFocalCrossentropy(alpha=alpha, gamma=2.0),
                  metrics=["accuracy"])
    return model


def main():
    import tensorflow as tf
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import recall_score, confusion_matrix
    from config import PRODUCTION_MODEL_SHA256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if hashlib.sha256(args.baseline.read_bytes()).hexdigest() != PRODUCTION_MODEL_SHA256:
        parser.error("Expected the pinned NammaRetina baseline")
    records = inventory(args.root)
    if not tf.config.list_physical_devices("GPU"):
        parser.error("Select a free GPU runtime for the full run")
    tf.keras.utils.set_random_seed(42)
    cv2.setNumThreads(1)
    labels = np.array([row[1] for row in records])
    groups = np.array([row[2] for row in records])
    split = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    train, val = next(split.split(labels, labels, groups))
    assert not set(groups[train]).intersection(groups[val])
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "split.npz", train=train, validation=val, ids=groups)
    train_ds = batches(tf, [records[i] for i in train], args.batch, True)
    val_ds = batches(tf, [records[i] for i in val], args.batch, False)
    counts = np.bincount(labels[train], minlength=5)
    alpha = np.sqrt(len(train) / (5 * counts))
    model = candidate(tf, args.baseline, alpha.tolist())

    class Validation(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            pred = np.argmax(self.model.predict(val_ds, verbose=0), axis=1)
            recall = recall_score(labels[val], pred, labels=range(5), average=None, zero_division=0)
            logs["val_macro_recall"] = float(recall.mean())
            result = dict(epoch=epoch + 1, recall=recall.tolist(), macro_recall=float(recall.mean()),
                          confusion=confusion_matrix(labels[val], pred, labels=range(5)).tolist())
            print(result)
            with (args.output / "validation.jsonl").open("a") as f:
                f.write(json.dumps(result) + "\n")

    model.fit(train_ds, epochs=args.epochs, callbacks=[
        Validation(),
        tf.keras.callbacks.ModelCheckpoint(str(args.output / "candidate.keras"),
            monitor="val_macro_recall", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_macro_recall", mode="max", patience=3),
    ])


if __name__ == "__main__":
    main()
