"""
Pre-deployment auditing framework for image-based diagnostic models.

Two commands are provided:

    python audit_framework.py train --data COVID-19_Radiography_Dataset
    python audit_framework.py audit --model outputs/best_model.keras

"train" fits the four-class VGG16 chest-radiograph classifier and evaluates it.
"audit" runs the four stages of the framework on a class-balanced test cohort:

    Stage I    Evidence from Grad-CAM++, Integrated Gradients, Occlusion
               Sensitivity and Layer-wise Relevance Propagation
    Stage II   One agreement network per operator, averaged into a consensus
    Stage III  Spectral partitioning into reasoning modes and their description
    Stage IV   Ablation of the image periphery and of the image centre

See README.txt for installation, data layout and outputs.
"""

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, calinski_harabasz_score, confusion_matrix,
    davies_bouldin_score, precision_recall_fscore_support, roc_auc_score,
    silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.utils import img_to_array, load_img

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 224
CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
OPERATORS = ["gradcampp", "integrated_gradients", "occlusion", "lrp"]
CONDITIONS = ["original", "periphery_ablated", "centre_ablated"]

TARGET_LAYER = "block5_conv3"     # Grad-CAM++ layer
GRID = 32                         # side of the common relevance grid
EPS = 1e-6                        # LRP and scaling stabiliser
BORDER_RATIO = 0.12               # relative width of the peripheral band
CENTRE_RATIO = 0.60               # relative side of the central square


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def list_images(data_dir):
    """Collect image paths and labels from <data_dir>/<class>/images."""
    rows = []
    for label_id, name in enumerate(CLASSES):
        folder = Path(data_dir) / name / "images"
        files = sorted(str(p) for p in folder.glob("*")
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        if not files:
            raise FileNotFoundError(f"No images found in {folder}")
        rows += [{"image_path": f, "label": name, "label_id": label_id}
                 for f in files]
    return pd.DataFrame(rows)


def split_data(df):
    """70/15/15 split at image level, stratified by class."""
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED,
                                   stratify=df["label_id"])
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED,
                                 stratify=rest["label_id"])
    return train, val, test


def make_dataset(df, batch_size, shuffle=False):
    def load(path, label):
        img = tf.image.decode_image(tf.io.read_file(path), channels=3,
                                    expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.cast(tf.image.resize(img, (IMG_SIZE, IMG_SIZE)), tf.float32)
        return preprocess_input(img), label

    ds = tf.data.Dataset.from_tensor_slices(
        (df["image_path"].values, df["label_id"].values.astype(np.int32)))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(min(len(df), 2000), seed=SEED,
                        reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_raw(path):
    """Read one image as raw RGB values in [0, 255]."""
    img = load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    return img_to_array(img).astype(np.float32)


def select_cohort(test_df, n_images):
    """Draw the same number of test images from every class at random."""
    per_class = n_images // len(CLASSES)
    if per_class < 1:
        raise ValueError("--n-images must be at least the number of classes")
    test_df = test_df.reset_index(drop=True)
    parts = []
    for name in CLASSES:
        group = test_df[test_df["label"] == name]
        if len(group) < per_class:
            raise ValueError(f"Class {name} has only {len(group)} test images")
        parts.append(group.sample(n=per_class, random_state=SEED))
    return (pd.concat(parts).sample(frac=1.0, random_state=SEED)
            .reset_index(drop=True))


# ----------------------------------------------------------------------------
# Classifier
# ----------------------------------------------------------------------------
def build_model(weights="imagenet"):
    """Frozen VGG16 base, global average pooling, dropout, softmax head."""
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image_input")
    base = VGG16(weights=weights, include_top=False, input_tensor=inputs)
    base.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling")(base.output)
    x = tf.keras.layers.Dropout(0.30, name="dropout")(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax",
                                    name="classification_head")(x)
    model = tf.keras.Model(inputs, outputs, name="covid_vgg16_classifier")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def predict(model, raw_images, batch_size=16):
    """Class probabilities for raw RGB images."""
    out = []
    for i in range(0, len(raw_images), batch_size):
        batch = preprocess_input(np.array(raw_images[i:i + batch_size],
                                          dtype=np.float32))
        out.append(model(batch, training=False).numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# Confidence intervals
# ----------------------------------------------------------------------------
def bootstrap_ci(statistic, n, n_boot=10000, seed=SEED):
    """95% percentile bootstrap interval; statistic receives an index array."""
    rng = np.random.default_rng(seed)
    values = [statistic(rng.integers(0, n, n)) for _ in range(n_boot)]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def wilson_ci(successes, n, z=1.959964):
    """95% Wilson interval for a proportion."""
    p = successes / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(centre - half), float(centre + half)


def weighted_auc(y, prob):
    """One-vs-rest AUC weighted by class frequency."""
    if len(np.unique(y)) < len(CLASSES):
        return np.nan
    return roc_auc_score(label_binarize(y, classes=range(len(CLASSES))), prob,
                         average="weighted")


def evaluate(y, prob):
    """Overall metrics and class-wise precision, recall, F1 and specificity."""
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="weighted", zero_division=0)
    overall = {"n": len(y), "accuracy": accuracy_score(y, pred),
               "precision_weighted": p, "recall_weighted": r,
               "f1_weighted": f, "auc_weighted": weighted_auc(y, prob)}
    labels = list(range(len(CLASSES)))
    cm = confusion_matrix(y, pred, labels=labels)
    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0)
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    per_class = pd.DataFrame({
        "class": CLASSES, "n": support, "precision": p, "recall": r, "f1": f,
        "specificity": tn / (cm.sum() - cm.sum(1))})
    cm = pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES],
                      columns=[f"pred_{c}" for c in CLASSES])
    return overall, per_class, cm


# ----------------------------------------------------------------------------
# Stage I: attribution operators
# Each operator returns one non-negative relevance map per image.
# ----------------------------------------------------------------------------
class GradCAMPlusPlus:
    """Grad-CAM++ with powers of the first-order probability gradient."""

    def __init__(self, model):
        self.model = tf.keras.Model(
            model.input, [model.get_layer(TARGET_LAYER).output, model.output])

    def __call__(self, raw, target):
        x = tf.constant(preprocess_input(raw[None].copy()))
        with tf.GradientTape() as tape:
            maps, prob = self.model(x, training=False)
            score = prob[:, target]
        grad = tape.gradient(score, maps)[0]
        maps = maps[0]
        eps = tf.keras.backend.epsilon()
        g2, g3 = grad ** 2, grad ** 3
        total = tf.reduce_sum(maps, axis=(0, 1), keepdims=True)
        alpha = g2 / (2.0 * g2 + total * g3 + eps)
        weights = tf.reduce_sum(alpha * tf.nn.relu(grad), axis=(0, 1))
        return tf.nn.relu(tf.reduce_sum(maps * weights, axis=-1)).numpy()


class IntegratedGradients:
    """Integrated Gradients from a black image, trapezoidal rule."""

    def __init__(self, model, steps=50, batch_size=16):
        self.model, self.steps, self.batch_size = model, steps, batch_size

    def __call__(self, raw, target):
        x = tf.constant(preprocess_input(raw[None].copy()))
        base = tf.constant(preprocess_input(np.zeros_like(raw)[None]))
        alphas = tf.reshape(tf.linspace(0.0, 1.0, self.steps + 1),
                            (-1, 1, 1, 1))
        grads = []
        for i in range(0, self.steps + 1, self.batch_size):
            points = base + alphas[i:i + self.batch_size] * (x - base)
            with tf.GradientTape() as tape:
                tape.watch(points)
                score = self.model(points, training=False)[:, target]
            grads.append(tape.gradient(score, points))
        grads = tf.concat(grads, axis=0)
        mean_grad = tf.reduce_mean((grads[:-1] + grads[1:]) / 2.0, axis=0)
        attribution = ((x[0] - base[0]) * mean_grad).numpy()
        return np.maximum(attribution, 0).sum(-1)


class OcclusionSensitivity:
    """Mean positive score drop over the black patches covering each pixel."""

    def __init__(self, model, patch=32, stride=16, batch_size=16):
        self.model, self.patch, self.batch_size = model, patch, batch_size
        last = IMG_SIZE - patch
        self.starts = sorted(set(range(0, last + 1, stride)) | {last})

    def __call__(self, raw, target):
        q = self.patch
        coords = [(y, x) for y in self.starts for x in self.starts]
        reference = predict(self.model, raw[None])[0, target]
        total = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
        count = np.zeros_like(total)
        for i in range(0, len(coords), self.batch_size):
            part = coords[i:i + self.batch_size]
            batch = np.repeat(raw[None], len(part), axis=0)
            for j, (y, x) in enumerate(part):
                batch[j, y:y + q, x:x + q] = 0.0
            scores = predict(self.model, batch, self.batch_size)[:, target]
            for (y, x), score in zip(part, scores):
                total[y:y + q, x:x + q] += max(reference - score, 0.0)
                count[y:y + q, x:x + q] += 1.0
        return total / np.maximum(count, 1.0)


class LayerwiseRelevance:
    """Layer-wise Relevance Propagation with the z+/epsilon rule."""

    def __init__(self, model):
        self.layers = [l for l in model.layers if isinstance(
            l, (tf.keras.layers.Conv2D, tf.keras.layers.MaxPooling2D))]
        gap = model.get_layer("global_average_pooling")
        self.activations = tf.keras.Model(
            model.input, [l.output for l in self.layers]
            + [gap.output, model.output])
        self.head = model.get_layer("classification_head").get_weights()[0]

    @staticmethod
    def _conv(a, rel, layer):
        w = tf.nn.relu(layer.get_weights()[0])
        a = tf.nn.relu(a)
        stride, pad = layer.strides, layer.padding.upper()
        z = tf.nn.conv2d(a, w, stride, pad) + EPS
        back = tf.nn.conv2d_transpose(rel / z, w, tf.shape(a), stride, pad)
        return a * back

    @staticmethod
    def _pool(a, rel, layer):
        """Pass relevance to the maximum of each pooling window."""
        with tf.GradientTape() as tape:
            tape.watch(a)
            out = tf.nn.max_pool2d(a, layer.pool_size, layer.strides,
                                   layer.padding.upper())
        return tape.gradient(out, a, output_gradients=rel)

    def __call__(self, raw, target):
        x = tf.constant(preprocess_input(raw[None].copy()))
        *acts, gap, prob = self.activations(x, training=False)
        # Softmax head, then global average pooling.
        z = np.maximum(gap[0], 0) * np.maximum(self.head[:, target], 0)
        rel_gap = z / (z.sum() + EPS) * float(prob[0, target])
        last = tf.nn.relu(acts[-1])
        rel = last / (tf.reduce_sum(last, (1, 2), keepdims=True) + EPS)
        rel = rel * tf.constant(rel_gap, tf.float32)
        # Convolutional base, from the last layer to the input.
        inputs = [x] + acts[:-1]
        for layer, a in zip(reversed(self.layers), reversed(inputs)):
            rule = (self._conv if isinstance(layer, tf.keras.layers.Conv2D)
                    else self._pool)
            rel = rule(a, rel, layer)
        rel = np.nan_to_num(rel[0].numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        return np.maximum(rel, 0).sum(-1)


def scale01(m):
    """Min-max scaling to [0, 1]; a constant map becomes zero."""
    m = np.maximum(np.nan_to_num(np.asarray(m, np.float32)), 0)
    span = m.max() - m.min()
    return (m - m.min()) / span if span > 0 else np.zeros_like(m)


def resize(m, side):
    return tf.image.resize(m[..., None], (side, side),
                           method="bilinear").numpy()[..., 0]


def common_grid(m):
    """Bring a relevance map to the GRID x GRID evidence grid in [0, 1]."""
    m = scale01(resize(np.asarray(m, np.float32), IMG_SIZE))
    return scale01(resize(m, GRID))


def elicit_evidence(operators, raw_images, targets, label=""):
    """Stage I. Returns {operator: array (n, GRID, GRID)}."""
    maps = {name: [] for name in operators}
    for i, (raw, target) in enumerate(zip(raw_images, targets), 1):
        for name, operator in operators.items():
            maps[name].append(common_grid(operator(raw, int(target))))
        print(f"\r  {label}: image {i}/{len(raw_images)}", end="", flush=True)
    print()
    return {name: np.stack(m) for name, m in maps.items()}


# ----------------------------------------------------------------------------
# Stage II: agreement networks and consensus
# ----------------------------------------------------------------------------
def agreement_network(maps, k, kappa, bandwidth="paper"):
    """Gaussian affinity with symmetric k-nearest-neighbour sparsification."""
    n = len(maps)
    # A spatial map is replicated over three channels (p = GRID * GRID * 3).
    vectors = np.repeat(maps.reshape(n, -1), 3, axis=1).astype(np.float64)
    delta = cdist(vectors, vectors, "sqeuclidean")
    np.fill_diagonal(delta, np.inf)
    k, kappa = min(k, n - 1), min(kappa, n - 1)
    kth = np.sort(delta, axis=1)[:, kappa - 1]
    if bandwidth == "paper":
        # tau is the median kappa-th smallest squared distance (Section 3.3).
        tau = np.median(kth)
    else:
        # tau is the median kappa-th smallest Euclidean distance.
        tau = np.median(np.sqrt(kth))
    tau = tau if tau > 0 else 1.0
    affinity = np.exp(-delta / (2.0 * tau ** 2))
    neighbours = np.argsort(delta, axis=1, kind="stable")[:, :k]
    keep = np.zeros((n, n), bool)
    keep[np.arange(n)[:, None], neighbours] = True
    network = np.where(keep | keep.T, affinity, 0.0)
    np.fill_diagonal(network, 0.0)
    return network


def consensus_network(evidence, weights, k, kappa, bandwidth):
    """Convex combination of the operator networks."""
    return sum(weights[name] * agreement_network(m, k, kappa, bandwidth)
               for name, m in evidence.items())


# ----------------------------------------------------------------------------
# Stage III: reasoning modes
# ----------------------------------------------------------------------------
def spectral_modes(network, k_max, n_min):
    """Eigengap selection followed by k-means on the spectral embedding."""
    n = len(network)
    degree = network.sum(1)
    if np.any(degree <= 0):
        raise ValueError("The consensus network contains an isolated node")
    root = 1.0 / np.sqrt(degree)
    laplacian = np.eye(n) - root[:, None] * network * root[None]
    values, vectors = np.linalg.eigh((laplacian + laplacian.T) / 2)

    # The absence of isolated nodes does not imply a connected network, so the
    # number of connected components is computed explicitly.
    n_components = connected_components(network > 0, directed=False)[0]

    k_max = min(k_max, n - 1)
    gaps = {r: values[r] - values[r - 1] for r in range(2, k_max + 1)}
    order = sorted(gaps, key=gaps.get, reverse=True)
    labels = None
    for r in order:
        # A partition with a mode below n_min is rejected and the next largest
        # eigengap is tried.
        t = vectors[:, :r]
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        candidate = KMeans(r, n_init=10, random_state=SEED).fit_predict(t)
        if np.bincount(candidate, minlength=r).min() >= n_min:
            labels = candidate
            break
    if labels is None:
        print("  Warning: no partition satisfies n_min; one mode is returned")
        labels, r = np.zeros(n, int), 1
    info = {"n_modes": int(r), "n_connected_components": int(n_components),
            "lambda_2": float(values[1]),
            "eigenvalues": [float(v) for v in values[:k_max + 1]]}
    return labels, info


def region_masks(side):
    """Boolean masks of the image regions on a side x side grid."""
    b = max(1, int(round(BORDER_RATIO * side)))
    c = int(round(CENTRE_RATIO * side))
    start = (side - c) // 2
    periphery = np.ones((side, side), bool)
    periphery[b:-b, b:-b] = False
    centre = np.zeros((side, side), bool)
    centre[start:start + c, start:start + c] = True
    edge = np.zeros(side, bool)
    edge[:b] = edge[-b:] = True
    upper = np.zeros((side, side), bool)
    upper[:side // 2] = True
    return {"centre": centre, "periphery": periphery,
            "corner": np.outer(edge, edge), "upper": upper, "lower": ~upper}


def describe_map(signature):
    """Relevance fraction per region, normalised entropy and peak location."""
    total = signature.sum()
    p = signature / total if total > 0 else signature
    out = {name: float(p[mask].sum())
           for name, mask in region_masks(len(signature)).items()}
    q = p[p > 0]
    out["entropy"] = float(-(q * np.log(q)).sum() / np.log(p.size))
    peak = np.unravel_index(signature.argmax(), signature.shape)
    out["peak_row"], out["peak_col"] = int(peak[0]), int(peak[1])
    return out


def label_mode(d, eta):
    """Geometric label: it does not imply verified anatomy or artefact."""
    if d["centre"] - d["periphery"] > eta:
        return "anatomically grounded"
    if d["periphery"] - d["centre"] > eta:
        return "periphery-driven"
    return "diffuse"


def validity_indices(mean_maps, labels):
    """Internal cluster validity, computed on the consensus relevance maps."""
    if not 1 < len(np.unique(labels)) < len(labels):
        return dict.fromkeys(
            ["silhouette", "davies_bouldin", "calinski_harabasz"], np.nan)
    x = mean_maps.reshape(len(mean_maps), -1)
    return {"silhouette": float(silhouette_score(x, labels)),
            "davies_bouldin": float(davies_bouldin_score(x, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(x, labels))}


def characterise(mean_maps, labels, y, pred, conf, eta):
    """Signature, spatial descriptors and composition of every mode."""
    rows, signatures = [], []
    for r in range(labels.max() + 1):
        member = labels == r
        signature = mean_maps[member].mean(0)
        d = describe_map(signature)
        counts = np.bincount(y[member], minlength=len(CLASSES))
        correct = int((pred[member] == y[member]).sum())
        low, high = wilson_ci(correct, int(member.sum()))
        rows.append({"mode": r, "label": label_mode(d, eta),
                     "n": int(member.sum()),
                     "dominant_class": CLASSES[counts.argmax()],
                     "purity": counts.max() / member.sum(),
                     "accuracy": correct / member.sum(),
                     "accuracy_ci_low": low, "accuracy_ci_high": high,
                     "mean_confidence": float(conf[member].mean()), **d})
        signatures.append(signature)
    return pd.DataFrame(rows), np.stack(signatures)


# ----------------------------------------------------------------------------
# Stage IV: ablation
# ----------------------------------------------------------------------------
def ablate(raw, condition):
    """Set the peripheral band or the central square to black."""
    if condition == "original":
        return raw
    region = {"periphery_ablated": "periphery",
              "centre_ablated": "centre"}[condition]
    out = raw.copy()
    out[region_masks(IMG_SIZE)[region]] = 0.0
    return out


def intervention_effect(p0, p1, target, y, n_boot):
    """Target-score drop, confidence drop and flip rate with 95% intervals."""
    idx = np.arange(len(target))
    drop = p0[idx, target] - p1[idx, target]
    conf_drop = p0.max(1) - p1.max(1)
    flip = p1.argmax(1) != target
    rows = []
    groups = [("All", np.ones(len(y), bool))]
    groups += [(name, y == c) for c, name in enumerate(CLASSES)]
    for name, g in groups:
        d, m = drop[g], int(g.sum())
        ci_d = bootstrap_ci(lambda i: d[i].mean(), m, n_boot)
        ci_f = wilson_ci(int(flip[g].sum()), m)
        rows.append({"class": name, "n": m, "target_score_drop": d.mean(),
                     "drop_ci_low": ci_d[0], "drop_ci_high": ci_d[1],
                     "confidence_drop": conf_drop[g].mean(),
                     "flip_rate": flip[g].mean(),
                     "flip_ci_low": ci_f[0], "flip_ci_high": ci_f[1]})
    return pd.DataFrame(rows)


def decision_criteria(modes, composition, effect, args):
    """Acceptance criteria 1 to 3. Criterion 4 needs a control mask."""
    flagged = modes.loc[
        modes["periphery"] - modes["centre"] > args.eta, "mode"].tolist()
    share = composition[flagged].sum(axis=1) / composition.sum(axis=1)
    exposed = share.index[share >= args.exposure_min].tolist()
    overall = effect[effect["class"] == "All"].iloc[0]
    material = bool(overall["flip_ci_low"] >= args.flip_min
                    and overall["drop_ci_low"] >= args.drop_min)
    if not flagged or not exposed:
        outcome = "accept"
    elif not material:
        outcome = "accept with monitoring"
    else:
        outcome = "withhold for: " + ", ".join(exposed)
    return {"criterion_1_flagged_modes": [int(m) for m in flagged],
            "criterion_2_exposed_classes": exposed,
            "criterion_3_material_effect": material,
            "criterion_4_equal_area_control": "not evaluated",
            "outcome": outcome,
            "note": "Passing the audit is not clearance for clinical use."}


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_signatures(signatures, modes, path):
    fig, axes = plt.subplots(1, len(signatures), squeeze=False,
                             figsize=(3.2 * len(signatures), 3.6))
    for ax, s, (_, row) in zip(axes[0], signatures, modes.iterrows()):
        ax.imshow(s, cmap="inferno")
        ax.set_title(f"Mode {row['mode']}: {row['label']}\n(n = {row['n']})",
                     fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_eigenvalues(values, path):
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(range(1, len(values) + 1), values, "o-", color="#1f4e79")
    ax.set_xlabel("Index")
    ax.set_ylabel("Eigenvalue of the normalised Laplacian")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------
def run_train(args):
    set_seed()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = dict(zip(["train", "val", "test"],
                      split_data(list_images(args.data))))
    for name, df in splits.items():
        df.to_csv(out / f"{name}_metadata.csv", index=False)
        print(f"{name}: {len(df)} images")

    y = splits["train"]["label_id"].values
    weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(
            str(out / "best_model.keras"), monitor="val_loss",
            save_best_only=True)]
    model = build_model(None if args.weights == "none" else args.weights)
    history = model.fit(
        make_dataset(splits["train"], args.batch_size, shuffle=True),
        validation_data=make_dataset(splits["val"], args.batch_size),
        epochs=args.epochs, callbacks=callbacks,
        class_weight={i: float(w) for i, w in enumerate(weights)},
        verbose=2)
    pd.DataFrame(history.history).to_csv(out / "history.csv", index=False)

    rows = []
    for name, df in splits.items():
        prob = model.predict(make_dataset(df, args.batch_size), verbose=0)
        y = df["label_id"].values
        overall, per_class, cm = evaluate(y, prob)
        if name == "test":
            pred = prob.argmax(1)
            overall["accuracy_ci_low"], overall["accuracy_ci_high"] = \
                bootstrap_ci(lambda i: (pred[i] == y[i]).mean(), len(y),
                             args.n_boot)
            overall["auc_ci_low"], overall["auc_ci_high"] = bootstrap_ci(
                lambda i: weighted_auc(y[i], prob[i]), len(y),
                min(args.n_boot, 2000))
            per_class.to_csv(out / "test_per_class_metrics.csv", index=False)
            cm.to_csv(out / "test_confusion_matrix.csv")
            pd.DataFrame(prob, columns=CLASSES).assign(
                true=df["label"].values,
                image_path=df["image_path"].values).to_csv(
                    out / "test_probabilities.csv", index=False)
        rows.append({"split": name, **overall})
    pd.DataFrame(rows).to_csv(out / "performance.csv", index=False)
    print(f"Finished. Files are in {out}")


def run_audit(args):
    set_seed()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(args.model)
    test_csv = args.test_csv or Path(args.model).parent / "test_metadata.csv"
    cohort = select_cohort(pd.read_csv(test_csv), args.n_images)
    y = cohort["label_id"].values
    raw = np.stack([load_raw(p) for p in cohort["image_path"]])

    # One operator object per method; every operator uses the same cohort.
    operators = {
        "gradcampp": GradCAMPlusPlus(model),
        "integrated_gradients": IntegratedGradients(model, args.ig_steps),
        "occlusion": OcclusionSensitivity(model, args.patch, args.stride),
        "lrp": LayerwiseRelevance(model)}
    w = np.asarray(args.op_weights, float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("--op-weights must be non-negative")
    weights = dict(zip(OPERATORS, w / w.sum()))

    p0 = predict(model, raw)
    target = p0.argmax(1)          # the class audited for each image
    effects, summary, info_all = {}, [], {}
    modes0 = composition0 = None

    for condition in CONDITIONS:
        print(condition)
        images = np.stack([ablate(x, condition) for x in raw])
        prob = p0 if condition == "original" else predict(model, images)

        evidence = elicit_evidence(operators, images, target, "Stage I")
        mean_maps = np.mean([evidence[o] for o in OPERATORS], axis=0)
        network = consensus_network(evidence, weights, args.k, args.kappa,
                                    args.bandwidth)
        labels, info = spectral_modes(network, args.k_max, args.n_min)
        modes, signatures = characterise(mean_maps, labels, y,
                                         prob.argmax(1), prob.max(1),
                                         args.eta)
        composition = pd.crosstab(cohort["label"], labels).reindex(
            CLASSES, fill_value=0)
        effect = intervention_effect(p0, prob, target, y, args.n_boot)

        folder = out / condition
        folder.mkdir(exist_ok=True)
        modes.to_csv(folder / "mode_profile.csv", index=False)
        composition.to_csv(folder / "class_by_mode.csv")
        cohort.assign(mode=labels, predicted=[CLASSES[c] for c in
                                              prob.argmax(1)],
                      confidence=prob.max(1),
                      target_score=prob[np.arange(len(y)), target]).to_csv(
                          folder / "image_level.csv", index=False)
        np.savez_compressed(folder / "evidence.npz", consensus=network,
                            signatures=signatures, **evidence)
        plot_signatures(signatures, modes, folder / "signatures.png")
        plot_eigenvalues(info["eigenvalues"], folder / "eigenvalues.png")
        if condition == "original":
            modes0, composition0 = modes, composition
        else:
            effect.to_csv(folder / "ablation_effect.csv", index=False)
            effects[condition] = effect

        d = describe_map(mean_maps.mean(0))
        all_images = effect[effect["class"] == "All"].iloc[0]
        summary.append({
            "condition": condition, "n_modes": info["n_modes"],
            "dominant_mode": modes.loc[modes["n"].idxmax(), "label"],
            "target_score_drop": all_images["target_score_drop"],
            "flip_rate": all_images["flip_rate"],
            "periphery": d["periphery"], "centre": d["centre"],
            **validity_indices(mean_maps, labels)})
        info_all[condition] = info

    pd.DataFrame(summary).to_csv(out / "condition_summary.csv", index=False)
    decision = decision_criteria(modes0, composition0,
                                 effects["periphery_ablated"], args)
    settings = {k: v for k, v in vars(args).items() if k != "func"}
    with open(out / "audit_report.json", "w") as f:
        json.dump({"decision": decision, "spectrum": info_all,
                   "settings": settings,
                   "seed": SEED}, f, indent=2, default=str)
    print(f"Outcome: {decision['outcome']}\nFinished. Files are in {out}")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train and evaluate the classifier",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    t.add_argument("--data", default="COVID-19_Radiography_Dataset",
                   help="dataset folder")
    t.add_argument("--out", default="outputs", help="output folder")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--weights", default="imagenet",
                   help="'imagenet', 'none' or a weights file")
    t.add_argument("--n-boot", type=int, default=10000,
                   help="bootstrap resamples")
    t.set_defaults(func=run_train)

    a = sub.add_parser("audit", help="run the four-stage audit",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    a.add_argument("--model", default="outputs/best_model.keras")
    a.add_argument("--test-csv", default=None,
                   help="test metadata; by default taken from the model folder")
    a.add_argument("--out", default="outputs/audit", help="output folder")
    a.add_argument("--n-images", type=int, default=100,
                   help="cohort size, divided equally over the classes")
    a.add_argument("--ig-steps", type=int, default=50)
    a.add_argument("--patch", type=int, default=32, help="occlusion patch")
    a.add_argument("--stride", type=int, default=16, help="occlusion stride")
    a.add_argument("--k", type=int, default=15, help="nearest neighbours")
    a.add_argument("--kappa", type=int, default=15,
                   help="neighbour rank that sets the kernel bandwidth")
    a.add_argument("--bandwidth", choices=["paper", "distance"],
                   default="paper",
                   help="median squared distance or median distance")
    a.add_argument("--op-weights", type=float, nargs=4, default=[1, 1, 1, 1],
                   metavar=("GC", "IG", "OS", "LRP"),
                   help="operator weights, normalised to sum to one")
    a.add_argument("--k-max", type=int, default=8, help="maximum mode count")
    a.add_argument("--n-min", type=int, default=5, help="minimum mode size")
    a.add_argument("--eta", type=float, default=0.05, help="labelling margin")
    a.add_argument("--exposure-min", type=float, default=0.50)
    a.add_argument("--flip-min", type=float, default=0.20)
    a.add_argument("--drop-min", type=float, default=0.10)
    a.add_argument("--n-boot", type=int, default=10000,
                   help="bootstrap resamples")
    a.set_defaults(func=run_audit)
    return p.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    arguments.func(arguments)
