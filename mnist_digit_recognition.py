"""
MNIST Handwritten Digit Recognition
====================================

Project: Handwritten digit recognition (0-9) on the MNIST dataset using
classical machine-learning algorithms in Python (scikit-learn).

Pipeline:
    1. Data loading  - load MNIST from local .npz (download if missing)
    2. Preprocessing - flatten -> normalize [0,1] -> PCA (dimensionality reduction)
    3. Models        - (a) Multi-Layer Perceptron (primary, neural network)
                      (b) Random Forest (baseline for comparison)
    4. Evaluation    - accuracy, classification report, confusion matrix
    5. Visualizations- dataset samples, confusion matrix, predictions, errors

Run:
    python mnist_digit_recognition.py
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.neural_network import MLPClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"
MNIST_FILE = DATA_DIR / "mnist.npz"
MNIST_URL = "https://s3.amazonaws.com/img-datasets/mnist.npz"

RANDOM_STATE = 42
PCA_COMPONENTS = 100           # reduce 784 -> 100 components (~95% variance)
MLP_HIDDEN = (256, 128)        # two hidden layers
MLP_MAX_ITER = 300
RF_N_ESTIMATORS = 200

# Matplotlib style
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 110
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_mnist():
    """Load MNIST. Download to data/mnist.npz on first run."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not MNIST_FILE.exists():
        print(f"[data] Downloading MNIST from {MNIST_URL} ...")
        urllib.request.urlretrieve(MNIST_URL, MNIST_FILE)
    with np.load(MNIST_FILE) as d:
        X_train, y_train = d["x_train"], d["y_train"]
        X_test, y_test = d["x_test"], d["y_test"]
    print(f"[data] Train: X={X_train.shape}, y={y_train.shape}")
    print(f"[data] Test : X={X_test.shape}, y={y_test.shape}")
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------
def preprocess(X_train, X_test):
    """Flatten, normalize to [0,1], then PCA for dimensionality reduction."""
    n_train, n_test = X_train.shape[0], X_test.shape[0]
    X_train_flat = X_train.reshape(n_train, -1).astype(np.float32) / 255.0
    X_test_flat = X_test.reshape(n_test, -1).astype(np.float32) / 255.0

    print(f"[prep] Flattened: train={X_train_flat.shape}, test={X_test_flat.shape}")

    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_flat)
    X_test_pca = pca.transform(X_test_flat)

    var_explained = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"[prep] PCA: {X_train_flat.shape[1]} -> {PCA_COMPONENTS} components, "
          f"cumulative variance explained = {var_explained:.4f}")

    return X_train_pca, X_test_pca, pca


# ---------------------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------------------
def train_mlp(X_train, y_train):
    """Primary model: Multi-Layer Perceptron (neural network)."""
    print(f"[model] Training MLP, hidden_layers={MLP_HIDDEN}, max_iter={MLP_MAX_ITER}")
    clf = MLPClassifier(
        hidden_layer_sizes=MLP_HIDDEN,
        activation="relu",
        solver="adam",
        alpha=1e-4,                       # L2 regularization
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=MLP_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=RANDOM_STATE,
        verbose=False,
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    print(f"[model] MLP trained in {time.time()-t0:.1f}s, "
          f"iterations={clf.n_iter_}, loss={clf.loss_:.4f}")
    return clf


def train_rf(X_train, y_train):
    """Baseline: Random Forest."""
    print(f"[model] Training Random Forest, n_estimators={RF_N_ESTIMATORS}")
    clf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=None,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    print(f"[model] Random Forest trained in {time.time()-t0:.1f}s")
    return clf


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------
def evaluate(clf, X_test, y_test, name: str):
    """Return dict of metrics + predictions for one model."""
    t0 = time.time()
    y_pred = clf.predict(X_test)
    infer_time = time.time() - t0

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, digits=4, output_dict=True
    )
    print(f"[eval] {name}: accuracy = {acc:.4f}, inference time = {infer_time:.2f}s")
    return {
        "name": name,
        "accuracy": float(acc),
        "inference_time_sec": float(infer_time),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "y_pred": y_pred.tolist(),
    }


# ---------------------------------------------------------------------------
# 5. Visualizations
# ---------------------------------------------------------------------------
def plot_dataset_samples(X, y, save_path):
    """Show the first 25 training images with their labels."""
    fig, axes = plt.subplots(5, 5, figsize=(7, 7))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i], cmap="gray")
        ax.set_title(f"label={y[i]}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("MNIST - sample training images", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[viz] Saved {save_path}")


def plot_confusion_matrix(cm, name, acc, save_path):
    """Heatmap of the confusion matrix."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"Confusion Matrix - {name}\n(accuracy = {acc:.4f})", fontsize=12)
    fig.colorbar(im, fraction=0.046, pad=0.04)

    n = cm.shape[0]
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=7)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[viz] Saved {save_path}")


def plot_predictions(X_test, y_test, y_pred, name, save_path):
    """Show 25 test images with predicted vs true labels."""
    fig, axes = plt.subplots(5, 5, figsize=(7, 7))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X_test[i], cmap="gray")
        true_l = y_test[i]
        pred_l = y_pred[i]
        color = "green" if true_l == pred_l else "red"
        ax.set_title(f"t={true_l} / p={pred_l}", fontsize=8, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Predictions on test set - {name}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[viz] Saved {save_path}")


def plot_misclassified(X_test, y_test, y_pred, name, save_path, n=15):
    """Show first n misclassified test samples."""
    wrong_idx = np.where(y_pred != y_test)[0][:n]
    if len(wrong_idx) == 0:
        print(f"[viz] No misclassifications for {name}, skipping {save_path}")
        return
    cols = 5
    rows = int(np.ceil(len(wrong_idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    if rows == 1:
        axes = axes.reshape(1, -1)
    for k, idx in enumerate(wrong_idx):
        r, c = divmod(k, cols)
        ax = axes[r, c]
        ax.imshow(X_test[idx], cmap="gray")
        ax.set_title(f"true={y_test[idx]}\npred={y_pred[idx]}", fontsize=8, color="red")
        ax.set_xticks([])
        ax.set_yticks([])
    for k in range(len(wrong_idx), rows * cols):
        r, c = divmod(k, cols)
        axes[r, c].axis("off")
    fig.suptitle(f"Misclassified examples - {name}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[viz] Saved {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data
    X_train, y_train, X_test, y_test = load_mnist()
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    # 2. Preprocess
    X_train_pca, X_test_pca, _ = preprocess(X_train, X_test)

    # 3. Train both models
    mlp = train_mlp(X_train_pca, y_train)
    rf = train_rf(X_train_pca, y_train)

    # 4. Evaluate
    res_mlp = evaluate(mlp, X_test_pca, y_test, "MLP")
    res_rf = evaluate(rf, X_test_pca, y_test, "RandomForest")

    # 5. Visualizations
    plot_dataset_samples(X_train, y_train, RESULTS_DIR / "dataset_samples.png")

    y_pred_mlp = np.array(res_mlp["y_pred"])
    y_pred_rf = np.array(res_rf["y_pred"])

    plot_confusion_matrix(np.array(res_mlp["confusion_matrix"]),
                          "MLP", res_mlp["accuracy"],
                          RESULTS_DIR / "confusion_matrix_mlp.png")
    plot_confusion_matrix(np.array(res_rf["confusion_matrix"]),
                          "RandomForest", res_rf["accuracy"],
                          RESULTS_DIR / "confusion_matrix_rf.png")

    plot_predictions(X_test, y_test, y_pred_mlp, "MLP",
                     RESULTS_DIR / "predictions_mlp.png")
    plot_predictions(X_test, y_test, y_pred_rf, "RandomForest",
                     RESULTS_DIR / "predictions_rf.png")

    plot_misclassified(X_test, y_test, y_pred_mlp, "MLP",
                       RESULTS_DIR / "misclassified_mlp.png")
    plot_misclassified(X_test, y_test, y_pred_rf, "RandomForest",
                       RESULTS_DIR / "misclassified_rf.png")

    # 6. Save metrics (drop raw predictions to keep file readable)
    summary = {
        "dataset": "MNIST",
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "image_size": [28, 28],
        "n_classes": 10,
        "preprocessing": {
            "flatten": 784,
            "normalization": "[0,1] by /255",
            "pca_components": PCA_COMPONENTS,
        },
        "models": {
            "MLP": {
                "type": "sklearn.neural_network.MLPClassifier",
                "hidden_layer_sizes": list(MLP_HIDDEN),
                "activation": "relu",
                "solver": "adam",
                "alpha": 1e-4,
                "max_iter": MLP_MAX_ITER,
                "actual_iterations": int(mlp.n_iter_),
                "final_loss": float(mlp.loss_),
                "accuracy": res_mlp["accuracy"],
                "inference_time_sec": res_mlp["inference_time_sec"],
                "classification_report": res_mlp["classification_report"],
            },
            "RandomForest": {
                "type": "sklearn.ensemble.RandomForestClassifier",
                "n_estimators": RF_N_ESTIMATORS,
                "accuracy": res_rf["accuracy"],
                "inference_time_sec": res_rf["inference_time_sec"],
                "classification_report": res_rf["classification_report"],
            },
        },
        "random_state": RANDOM_STATE,
    }
    summary_path = RESULTS_DIR / "metrics.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] Metrics saved to {summary_path}")

    # Console summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Model':<15} {'Accuracy':>10} {'Inference(s)':>15}")
    print("-" * 60)
    print(f"{'MLP':<15} {res_mlp['accuracy']:>10.4f} {res_mlp['inference_time_sec']:>15.2f}")
    print(f"{'RandomForest':<15} {res_rf['accuracy']:>10.4f} {res_rf['inference_time_sec']:>15.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
