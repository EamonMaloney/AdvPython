import csv

from sklearn.metrics import f1_score, precision_score, recall_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

METRICS = {
    "precision": precision_score,
    "recall": recall_score,
    "f1": f1_score,
    "f-1": f1_score,
}


def load_results(path, threshold=0.5):
    """Read a results tsv and return true labels and thresholded predictions"""
    y_true, y_pred = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            y_true.append(int(row["label"]))
            y_pred.append(int(float(row["score"]) >= threshold))
    return y_true, y_pred


def evaluate(results, metric, threshold=0.5):
    """Score a results file with precision, recall, or f1"""
    key = metric.lower()
    if key not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; choose from {list(METRICS)}")
    y_true, y_pred = load_results(results, threshold)
    return METRICS[key](y_true, y_pred, zero_division=0)

def load_scores(path):
    """Read a results tsv then return true labels and raw scores"""
    y_true, scores = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            y_true.append(int(row["label"]))
            scores.append(float(row["score"]))
    return y_true, scores


def tune_threshold(results, plot_path=None, title=""):
    """Plot precision/recall vs threshold and return the F-1-maximizing threshold"""
    y_true, scores = load_scores(results)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    best = int(np.argmax(f1))

    if plot_path:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(thresholds, precision, label="Precision")
        ax.plot(thresholds, recall, label="Recall")
        ax.plot(thresholds, f1, "--", label="F1")
        ax.axvline(thresholds[best], color="gray", linestyle=":",
                   label=f"Best threshold = {thresholds[best]:.3f}")
        ax.set(xlabel="Threshold", ylabel="Score", ylim=(0, 1.02), title=title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return float(thresholds[best]), float(f1[best])

