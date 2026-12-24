"""Three rhythm scorers for one live attempt against a personal profile."""
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "typeprint_live_mlp.npz"
MODEL_KEYS = ("neural", "fuzzy", "hybrid")
RULE_OUTPUT = np.array([[1., .76, .22], [.76, .52, .15], [.22, .15, .02]])
FUZZY_LABELS = ("close", "moderate", "far")


def timing_features(vector, center, scale, length, boundary):
    residual = np.abs(vector - center) / scale / boundary
    holds, gaps = residual[..., :length], residual[..., length:]
    return np.stack((holds.mean(axis=-1), gaps.mean(axis=-1),
                     np.quantile(holds, .85, axis=-1), np.quantile(gaps, .85, axis=-1)), axis=-1)


def fuzzy_membership(values):
    close = np.clip((.9 - values) / .65, 0, 1)
    far = np.clip((values - .9) / .85, 0, 1)
    return np.stack((close, 1 - close - far, far), axis=-1)


def fuzzy_score(features):
    holds = fuzzy_membership(features[..., 0])
    gaps = fuzzy_membership(features[..., 1])
    strengths = holds[..., :, None] * gaps[..., None, :]
    return (strengths * RULE_OUTPUT).sum(axis=(-2, -1)), strengths


def neural_score(features, model):
    normalized = (np.log1p(features) - model["mean"]) / model["scale"]
    hidden = np.tanh(normalized @ model["hidden_w"] + model["hidden_b"])
    logits = (hidden @ model["output_w"] + model["output_b"])[..., 0]
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def model_scores(features, model):
    neural = neural_score(features, model)
    fuzzy, rules = fuzzy_score(features)
    hybrid = .6 * neural + .4 * fuzzy
    return np.stack((neural, fuzzy, hybrid), axis=-1), rules


@lru_cache(maxsize=1)
def load_model():
    with np.load(WEIGHTS, allow_pickle=False) as file:
        return dict(file)


def analyze_rhythm(vector, center, scale, length, boundary):
    features = timing_features(vector, center, scale, length, boundary)
    model = load_model()
    scores, strengths = model_scores(features, model)
    decisions = []
    for key, score, threshold in zip(MODEL_KEYS, scores, model["thresholds"]):
        decisions.append({
            "key": key, "score": float(score), "threshold": float(threshold),
            "decision": "Accept" if score >= threshold else "Decline",
        })
    hold_rule, gap_rule = np.unravel_index(strengths.argmax(), strengths.shape)
    rule = {"holds": FUZZY_LABELS[hold_rule], "intervals": FUZZY_LABELS[gap_rule],
            "strength": float(strengths[hold_rule, gap_rule])}
    return decisions, features.tolist(), rule
