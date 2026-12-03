"""Validation metrics and the row-wise percentile bootstrap used in Section 5.1."""

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score


def summarize(truth, prediction, target, n_boot=2000, seed=42):
    truth = np.asarray(truth).reshape(-1)
    prediction = np.asarray(prediction).reshape(-1)
    if len(truth) != len(prediction) or not len(truth):
        raise ValueError("Expected paired observations and predictions")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(truth), size=(n_boot, len(truth)))
    yt, yp = truth[indices], prediction[indices]
    if target == "h2a":
        point = {
            "accuracy": ((prediction >= 0.5) == truth).mean(),
            "roc_auc": roc_auc_score(truth, prediction),
        }
        accuracy = ((yp >= 0.5) == yt).mean(axis=1)
        aucs = [
            roc_auc_score(y, prob)
            for y, prob in zip(yt, yp, strict=True)
            if y.min() != y.max()
        ]
        samples = {"accuracy": accuracy, "roc_auc": aucs}
    else:
        error = np.abs(prediction - truth)
        errors = np.abs(yp - yt)
        point = {
            "mape": 100 * (error / (np.abs(truth) + 1e-7)).mean(),
            "mae": error.mean(),
            "r2": r2_score(truth, prediction),
        }
        total = ((yt - yt.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        valid = total > 0
        samples = {
            "mape": 100 * (errors / (np.abs(yt) + 1e-7)).mean(axis=1),
            "mae": errors.mean(axis=1),
            "r2": 1 - (errors[valid] ** 2).sum(axis=1) / total[valid],
        }
    return {
        key: (value, *np.percentile(samples[key], [2.5, 97.5]))
        for key, value in point.items()
    }
