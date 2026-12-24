"""Train length-independent live scorers and evaluate on disjoint CMU typists."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.live import InputError, calibrate
from app.live_models import MODEL_KEYS, ROOT, WEIGHTS, model_scores, timing_features


def build_examples(data, subjects):
    features, labels, profiles = [], [], 0
    for owner in subjects:
        enrollment = data[owner][0][[0, 5, 10, 15, 20, 25, 30, 35]]
        length = (enrollment.shape[1] + 1) // 2
        try:
            center, scale, boundary = calibrate(enrollment, length)
        except InputError:
            continue
        genuine = data[owner][1:].reshape(-1, enrollment.shape[1])[::3]
        other = [data[person][1:, ::5].reshape(-1, enrollment.shape[1])
                 for person in subjects if person != owner]
        impostors = np.concatenate(other)
        # Balanced examples across classes, drawn uniformly across other typists.
        impostors = impostors[np.linspace(0, len(impostors) - 1, num=len(genuine), dtype=int)]
        features.append(timing_features(np.vstack((genuine, impostors)), center, scale, length, boundary))
        labels.extend([True] * len(genuine) + [False] * len(impostors))
        profiles += 1
    return np.vstack(features), np.array(labels), profiles


def rates(predicted, genuine):
    far = predicted[~genuine].mean()
    frr = (~predicted[genuine]).mean()
    return {"accuracy": float((predicted == genuine).mean()), "far": float(far), "frr": float(frr)}


def fit_monotonic_mlp(features, genuine):
    """Fit a tanh hidden layer whose match score cannot rise with larger deviations."""
    width = 8
    rng = np.random.default_rng(42)
    initial = np.r_[-rng.uniform(.1, .3, (4, width)).ravel(),
                    rng.uniform(-.5, .5, width), rng.uniform(.1, .3, width), 0.]
    bounds = [(None, 0)] * (4 * width) + [(None, None)] * width + [(0, None)] * width + [(None, None)]

    def unpack(parameters):
        hidden_w = parameters[:4 * width].reshape(4, width)
        return hidden_w, parameters[4 * width:5 * width], parameters[5 * width:6 * width], parameters[-1]

    def loss(parameters):
        hidden_w, hidden_b, output_w, output_b = unpack(parameters)
        hidden = np.tanh(features @ hidden_w + hidden_b)
        logits = hidden @ output_w + output_b
        derivative = (expit(logits) - genuine) / len(genuine)
        hidden_derivative = derivative[:, None] * output_w * (1 - hidden**2)
        gradient = np.r_[(features.T @ hidden_derivative).ravel(), hidden_derivative.sum(axis=0),
                         hidden.T @ derivative, derivative.sum()]
        regularization = 0.001
        objective = np.mean(np.logaddexp(0, logits) - genuine * logits)
        return objective + regularization * (parameters @ parameters), gradient + 2 * regularization * parameters

    fit = minimize(loss, initial, jac=True, method="L-BFGS-B", bounds=bounds)
    if not fit.success:
        raise RuntimeError(f"Could not train monotonic neural network: {fit.message}")
    hidden_w, hidden_b, output_w, output_b = unpack(fit.x)
    return {"hidden_w": hidden_w, "hidden_b": hidden_b,
            "output_w": output_w[:, None], "output_b": np.array([output_b])}


def main():
    rows = pd.read_csv(ROOT / "data/raw/DSL-StrongPasswordData.csv")
    holds = [key for key in rows if key.startswith("H.")]
    gaps = [key for key in rows if key.startswith("DD.")]
    columns = holds + gaps
    groups = {
        subject: rows.sort_values(["sessionIndex", "rep"])[columns].to_numpy().reshape(8, 50, len(columns)) * 1000
        for subject, rows in rows.groupby("subject")
    }
    subjects = np.random.default_rng(42).permutation(list(groups))
    train, train_y, train_profiles = build_examples(groups, subjects[:31])
    val, val_y, val_profiles = build_examples(groups, subjects[31:41])
    test, test_y, test_profiles = build_examples(groups, subjects[41:])
    scaler = StandardScaler().fit(np.log1p(train))
    weights = {"mean": scaler.mean_, "scale": scaler.scale_,
               **fit_monotonic_mlp(scaler.transform(np.log1p(train)), train_y)}
    val_scores, _ = model_scores(val, weights)
    test_scores, _ = model_scores(test, weights)
    candidates = np.linspace(.10, .90, 81)
    thresholds = []
    metrics = {}
    for index, key in enumerate(MODEL_KEYS):
        scores = val_scores[:, index]
        threshold = max(candidates, key=lambda value: (
            rates(scores >= value, val_y)["accuracy"], -abs(value - .5)
        ))
        thresholds.append(threshold)
        metrics[key] = {"threshold": float(threshold), **rates(test_scores[:, index] >= threshold, test_y)}
    np.savez(WEIGHTS, **weights, thresholds=thresholds)
    report = {"enrolled_typists": [train_profiles, val_profiles, test_profiles],
              "attempt_counts": [len(train_y), len(val_y), len(test_y)], "held_out": metrics}
    (ROOT / "results/metrics/typeprint_live_cmu.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
