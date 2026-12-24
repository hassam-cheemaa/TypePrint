"""Validation-only selection. Keeps original notebook artifacts intact."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.engine import IDS, Engine, Mamdani, Profile, TERMS, feature_matrix, load_json

MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "metrics"
DATA = ROOT / "data" / "processed"
NAMES = ["MLP", "Mamdani FIS", "Hybrid"]


def selection(scores, labels):
    unique = np.unique(scores)
    limits = np.r_[np.nextafter(unique[0], -np.inf),
                   unique[:-1] + np.diff(unique) / 2,
                   np.nextafter(unique[-1], np.inf)]
    accepted = scores[:, None] >= limits
    errors = (accepted != labels[:, None]).mean(axis=0)
    far = accepted[labels == 0].mean(axis=0)
    chosen = np.lexsort((-limits, far, errors))[0]
    return float(limits[chosen]), (float(errors[chosen]), float(far[chosen]))


def metrics(scores, labels, thresholds):
    out = []
    for name, score, threshold in zip(NAMES, scores, thresholds, strict=True):
        p = (score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, p, labels=[0, 1]).ravel()
        out.append(dict(Model=name, Accuracy=float((p == labels).mean()),
                        Precision=precision_score(labels, p, zero_division=0),
                        Recall=recall_score(labels, p), F1=f1_score(labels, p, zero_division=0),
                        FAR=fp / (fp + tn), FRR=fn / (fn + tp),
                        TN=tn, FP=fp, FN=fn, TP=tp, Threshold=threshold))
    return pd.DataFrame(out)


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    train, val, test = [pd.read_csv(DATA / f"{n}.csv") for n in ("train", "validation", "test")]
    labels = train.label.to_numpy()
    vlabels = val.label.to_numpy()
    profile_cfg = load_json(MODELS / "typeprint_fis.json")
    hybrid_cfg = load_json(MODELS / "typeprint_hybrid.json")
    profile = Profile(profile_cfg)
    genuine = train.loc[train.label.eq(1)]
    columns = train.filter(regex=r"^(H|DD|UD)\.").columns.tolist()
    medians = genuine[columns].median().to_list()
    scales = genuine[columns].std(ddof=0).clip(lower=1e-6).to_list()

    candidates = []
    best = None
    for mode in ("raw", "deviation", "combined"):
        recipe = dict(mode=mode, columns=columns, median=medians, scale=scales)
        scaler = StandardScaler()
        x = scaler.fit_transform(feature_matrix(train, recipe))
        xv = scaler.transform(feature_matrix(val, recipe))
        for layers in ((32, 16), (64, 32)):
            for alpha in (.001, .03, .2):
                for seed in (42, 7):
                    model = MLPClassifier(hidden_layer_sizes=layers, alpha=alpha,
                                          random_state=seed, learning_rate_init=.001,
                                          batch_size=32, max_iter=120, tol=.0001)
                    model.fit(x, labels)
                    scores = model.predict_proba(xv)[:, 1]
                    threshold, key = selection(scores, vlabels)
                    candidates.append(dict(Features=mode, Layers=str(layers), Alpha=alpha,
                                           Seed=seed, Threshold=threshold,
                                           ValidationAccuracy=1-key[0], ValidationFAR=key[1]))
                    if best is None or key < best[0]:
                        best = (key, recipe, scaler, model, scores, threshold)
    pd.DataFrame(candidates).to_csv(RESULTS / "typeprint_validation_search.csv", index=False)
    _, recipe, scaler, model, mlp_val, mlp_threshold = best

    hv, dv = profile.deviation(val)
    ht, dt = profile.deviation(genuine)
    quantile_sets = [(0.25, 0.5, 0.75), (0.35, 0.65, 0.9), (0.5, 0.75, 0.95)]
    best_fis = None
    best_hybrid = None
    for q in quantile_sets:
        fh, fd = np.quantile(ht, q).tolist(), np.quantile(dt, q).tolist()
        fis = Mamdani(fh, fd, profile_cfg["rules"], [0,.5,1], TERMS, 1001)
        s = fis.batch(hv,dv)
        thr, key = selection(s,vlabels)
        if best_fis is None or key < best_fis[0]:
            best_fis = (key, fh, fd, thr)
        hdev = np.quantile((ht + dt) / 2, q).tolist()
        for points in ([0,.5,1],[0,.35,.8],[.1,.6,.95]):
            hf = Mamdani(points,hdev,hybrid_cfg["rules"],[0,.5,1],
                         ("Reject","Uncertain","Accept"),1001)
            s = hf.batch(mlp_val,(hv+dv)/2)
            thr,key = selection(s,vlabels)
            if best_hybrid is None or key < best_hybrid[0]:
                best_hybrid = (key, points, hdev, thr)
    _, fh, fd, fis_threshold = best_fis
    _, hs, hd, hybrid_threshold = best_hybrid
    config = dict(recipe=recipe, profile=profile_cfg,
                  fis=dict(hold=fh, dd=fd, rules=profile_cfg["rules"]),
                  hybrid=dict(mlp=hs, deviation=hd, rules=hybrid_cfg["rules"],
                              uncertain_lower=min(1/3, hybrid_threshold)),
                  thresholds=dict(mlp=mlp_threshold,fis=fis_threshold,hybrid=hybrid_threshold),
                  training=dict(layers=list(model.hidden_layer_sizes), alpha=model.alpha,
                                seed=model.random_state, epochs=model.n_iter_))
    (MODELS / "typeprint_demo.json").write_text(json.dumps(config, indent=2) + "\n")
    params = {"mean":scaler.mean_, "scale":scaler.scale_, "layers":len(model.coefs_)}
    for i,(w,b) in enumerate(zip(model.coefs_,model.intercepts_,strict=True)):
        params.update({f"w{i}":w,f"b{i}":b})
    np.savez_compressed(MODELS / "typeprint_demo_mlp.npz", **params)
    engine = Engine()
    thresholds = list(config["thresholds"].values())
    for name, frame in [("validation",val), ("test",test)]:
        scores = engine.scores(frame)
        summary = metrics(scores,frame.label.to_numpy(),thresholds)
        summary.to_csv(RESULTS / f"typeprint_revised_{name}_comparison.csv", index=False)
        pred = frame[IDS+["label"]].copy()
        for k,s,t in zip(("mlp","fis","hybrid"),scores,thresholds,strict=True):
            pred[f"{k}_score"] = s
            pred[f"{k}_prediction"] = (s>=t).astype(int)
        pred["hybrid_decision"] = np.where(pred.hybrid_prediction.eq(1),"Accept",
            np.where(pred.hybrid_score.ge(config["hybrid"]["uncertain_lower"]), "Uncertain","Reject"))
        pred.to_csv(RESULTS / f"typeprint_revised_{name}_predictions.csv", index=False)
        print(name, "\n", summary.to_string(index=False), flush=True)
    pd.DataFrame(dict(epoch=np.arange(1,len(model.loss_curve_)+1),loss=model.loss_curve_)).to_csv(
        RESULTS / "typeprint_revised_mlp_loss.csv",index=False)
    print("Selected model:", recipe["mode"], config["training"], flush=True)

if __name__ == "__main__":
    main()
