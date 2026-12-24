"""NumPy/scikit-fuzzy inference for the TypePrint benchmark demo."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from skfuzzy.defuzzify import defuzz

ROOT = Path(__file__).resolve().parents[1]
IDS = ["subject", "sessionIndex", "rep"]
TERMS = ("Low", "Medium", "High")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def memberships(x, points, terms=TERMS):
    return {
        term: np.interp(x, points, np.eye(3)[i])
        for i, term in enumerate(terms)
    }


class Mamdani:
    def __init__(self, left, right, rules, points, output_terms, count):
        self.left = left
        self.right = right
        self.rules = rules
        self.grid = np.linspace(0, 1, count)
        self.outputs = memberships(self.grid, points, output_terms)

    def infer(self, left, right, trace=False):
        a = memberships(left, self.left)
        b = memberships(right, self.right)
        combined = np.zeros_like(self.grid)
        fired = []
        for x in TERMS:
            for y in TERMS:
                strength = float(min(a[x], b[y]))
                if strength <= 0:
                    continue
                outcome = self.rules[x][y]
                np.maximum(combined, np.minimum(strength, self.outputs[outcome]), out=combined)
                if trace:
                    fired.append(dict(left=x, right=y, output=outcome, strength=strength))
        value = float(defuzz(self.grid, combined, "centroid"))
        return (value, fired) if trace else value

    def batch(self, left, right):
        return np.array([self.infer(a, b) for a, b in zip(left, right, strict=True)])


class Profile:
    def __init__(self, config):
        self.hold = config["hold_columns"]
        self.dd = config["dd_columns"]
        self.median = pd.Series(config["profile_median"])
        self.scale = pd.Series(config["profile_scale"])

    def deviation(self, frame):
        columns = self.hold + self.dd
        distance = (frame[columns] - self.median[columns]).abs() / self.scale[columns]
        return distance[self.hold].mean(axis=1).to_numpy(), distance[self.dd].mean(axis=1).to_numpy()


def feature_matrix(frame, recipe):
    raw = frame[recipe["columns"]].to_numpy(dtype=float)
    mode = recipe["mode"]
    if mode == "raw":
        return raw
    deviation = np.abs((raw - np.array(recipe["median"])) / np.array(recipe["scale"]))
    return deviation if mode == "deviation" else np.column_stack((raw, deviation))


class Engine:
    def __init__(self, root=ROOT):
        self.root = root
        models = root / "models"
        c = self.config = load_json(models / "typeprint_demo.json")
        self.profile = Profile(c["profile"])
        with np.load(models / "typeprint_demo_mlp.npz", allow_pickle=False) as w:
            self.mean, self.scale = w["mean"], w["scale"]
            self.weights = [(w[f"w{i}"], w[f"b{i}"]) for i in range(int(w["layers"]))]
        f = c["fis"]
        h = c["hybrid"]
        self.fis = Mamdani(f["hold"], f["dd"], f["rules"], [0, .5, 1], TERMS, 1001)
        self.hybrid = Mamdani(h["mlp"], h["deviation"], h["rules"], [0, .5, 1],
                              ("Reject", "Uncertain", "Accept"), 1001)

    def mlp_scores(self, frame):
        x = (feature_matrix(frame, self.config["recipe"]) - self.mean) / self.scale
        for index, (w, b) in enumerate(self.weights):
            x = x @ w + b
            if index < len(self.weights) - 1:
                x = np.maximum(x, 0)
        return expit(x.ravel())

    def scores(self, frame):
        hold, dd = self.profile.deviation(frame)
        mlp = self.mlp_scores(frame)
        return mlp, self.fis.batch(hold, dd), self.hybrid.batch(mlp, (hold + dd) / 2)

    def infer(self, frame):
        hold, dd = self.profile.deviation(frame)
        mlp = float(self.mlp_scores(frame)[0])
        fis, fis_rules = self.fis.infer(hold[0], dd[0], trace=True)
        hybrid, hybrid_rules = self.hybrid.infer(mlp, (hold[0] + dd[0]) / 2, trace=True)
        c = self.config
        decisions = []
        for key, score, rules in [
            ("mlp", mlp, []), ("fis", fis, fis_rules), ("hybrid", hybrid, hybrid_rules)
        ]:
            threshold = c["thresholds"][key]
            result = "Accept" if score >= threshold else "Reject"
            if key == "hybrid" and c["hybrid"]["uncertain_lower"] <= score < threshold:
                result = "Uncertain"
            decisions.append(dict(key=key, score=score, threshold=threshold, decision=result, rules=rules))
        row = frame.iloc[0]
        return {
            "models": decisions,
            "timings": [
                {"key": key[2:], "ms": round(float(row[key]) * 1000, 1)}
                for key in self.profile.hold
            ],
            "deviations": {"hold": float(hold[0]), "interval": float(dd[0]),
                           "combined": float((hold[0] + dd[0]) / 2)},
            "truth": "Genuine" if row["label"] == 1 else "Impostor",
        }
