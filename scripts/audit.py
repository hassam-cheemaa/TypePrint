"""Audit benchmark lineage, original checkpoint inference, and revised offline artifacts."""
import collections
import io
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.engine import Engine, IDS, Mamdani, Profile, TERMS, load_json
from scripts.improve import metrics

MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "metrics"


def load_original_mlp(path):
    """Read only the tensor and metadata types in the original local checkpoint."""
    class FloatStorage:
        dtype = np.dtype("<f4")

    class DoubleStorage:
        dtype = np.dtype("<f8")

    def tensor(data, offset, shape, stride, _requires_grad, _hooks):
        if offset < 0 or len(shape) != len(stride) or any(s < 0 for s in stride):
            raise ValueError("Unsupported checkpoint tensor.")
        return np.ndarray(shape, dtype=data.dtype, buffer=data,
                          offset=offset * data.itemsize,
                          strides=tuple(s * data.itemsize for s in stride)).copy()

    supported = {
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): tensor,
        ("torch", "FloatStorage"): FloatStorage,
        ("torch", "DoubleStorage"): DoubleStorage,
    }

    with zipfile.ZipFile(path) as archive:
        manifest, = [item for item in archive.namelist() if item.endswith("/data.pkl")]
        prefix = manifest.rsplit("/", 1)[0]

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) not in supported:
                    raise pickle.UnpicklingError(f"Unsupported checkpoint type {module}.{name}")
                return supported[(module, name)]

            def persistent_load(self, value):
                kind, storage, key, device, size = value
                if (kind != "storage" or storage not in (FloatStorage, DoubleStorage)
                        or not str(key).isdigit() or device != "cpu"):
                    raise pickle.UnpicklingError("Unsupported checkpoint storage.")
                content = archive.read(f"{prefix}/data/{key}")
                data = np.frombuffer(content, dtype=storage.dtype)
                if data.size != size:
                    raise pickle.UnpicklingError("Checkpoint storage size differs.")
                return data

        return Reader(io.BytesIO(archive.read(manifest))).load()


def read_inputs():
    raw = pd.read_csv(ROOT / "data/raw/DSL-StrongPasswordData.csv")
    splits = [pd.read_csv(ROOT / f"data/processed/{name}.csv")
              for name in ("train", "validation", "test")]
    assert raw.shape == (20400,34)
    assert not raw.duplicated(IDS).any()
    assert raw.subject.nunique() == 51
    original = raw.set_index(IDS)
    people = set()
    rows = set()
    for frame, sessions, counts in zip(splits, [range(1,5),range(5,7),range(7,9)],
                                      [(200,300),(100,100),(100,100)], strict=True):
        indexed = frame.set_index(IDS).drop(columns="label")
        pd.testing.assert_frame_equal(indexed,original.loc[indexed.index],check_exact=False,
                                      rtol=1e-12,atol=1e-12)
        ids = set(indexed.index)
        assert len(ids) == len(indexed) and not (ids & rows)
        rows |= ids
        assert np.array_equal(frame.label, frame.subject.eq("s002").astype(int))
        assert set(frame.loc[frame.label.eq(1),"sessionIndex"]) == set(sessions)
        impostors = set(frame.loc[frame.label.eq(0),"subject"])
        assert not (people & impostors)
        people |= impostors
        assert (int(frame.label.sum()), int(frame.label.eq(0).sum())) == counts
        assert np.isfinite(indexed.to_numpy(dtype=float)).all()
    print("Verified dataset, label lineage, all partition counts and train/validation/test separation.")
    return splits


def verify_predictions(frame, scores, filename, thresholds, comparison=None):
    predictions = pd.read_csv(RESULTS / filename)
    pd.testing.assert_frame_equal(predictions[IDS+["label"]],frame[IDS+["label"]])
    for name, values, threshold in zip(("mlp","fis","hybrid"),scores,thresholds,strict=True):
        if f"{name}_score" in predictions:
            np.testing.assert_allclose(values,predictions[f"{name}_score"],atol=2e-6,rtol=1e-5)
        if f"{name}_prediction" in predictions:
            np.testing.assert_array_equal(values >= threshold,predictions[f"{name}_prediction"].astype(bool))
    if comparison:
        csv = pd.read_csv(RESULTS / comparison)
        result = metrics(scores,frame.label.to_numpy(),thresholds)
        keys = ["Accuracy","Precision","Recall","F1","FAR","FRR","TN","FP","FN","TP"]
        np.testing.assert_allclose(result[keys],csv[keys],atol=1e-10)


def main():
    train,val,test = read_inputs()
    cp = load_original_mlp(MODELS / "typeprint_mlp.pt")
    f = load_json(MODELS / "typeprint_fis.json")
    h = load_json(MODELS / "typeprint_hybrid.json")
    profile = Profile(f)
    fmodel = Mamdani(f["input_breakpoints"]["hold_deviation"],
                     f["input_breakpoints"]["dd_deviation"],f["rules"],
                     f["output_breakpoints"],TERMS,f["output_grid_points"])
    hmodel = Mamdani(h["score_breakpoints"],h["deviation_breakpoints"],h["rules"],
                    h["output_breakpoints"],("Reject","Uncertain","Accept"),h["output_grid_points"])
    thresholds = [cp["decision_threshold"],f["decision_threshold"],h["accept_boundary"]]
    weights = cp["model_state_dict"]
    layer_names = [k.removesuffix(".weight") for k in weights if k.endswith(".weight")]
    features = cp["timing_columns"]

    def baseline(frame):
        x = ((frame[features].to_numpy() - cp["scaler_mean"]) / cp["scaler_scale"]).astype(np.float32)
        for i,k in enumerate(layer_names):
            x = x @ weights[f"{k}.weight"].T + weights[f"{k}.bias"]
            if i < len(layer_names) - 1:
                x = np.maximum(x,0)
        mlp = expit(x.ravel())
        a,b = profile.deviation(frame)
        return mlp, fmodel.batch(a,b), hmodel.batch(mlp,(a+b)/2)

    val_scores = baseline(val)
    for key,values in zip(("mlp","fis_centroid","hybrid"),val_scores,strict=True):
        name = key.split("_")[0]
        table = pd.read_csv(RESULTS / f"{name}_validation_predictions.csv")
        pd.testing.assert_frame_equal(table[IDS+["label"]],val[IDS+["label"]])
        np.testing.assert_allclose(values,table[f"{key}_score"],atol=2e-6,rtol=1e-5)
        col = f"{name}_prediction"
        if col in table:
            np.testing.assert_array_equal(values>=thresholds[["mlp","fis","hybrid"].index(name)],
                                         table[col].astype(bool))
    verify_predictions(test,baseline(test),"typeprint_test_predictions.csv",thresholds,
                       "typeprint_test_comparison.csv")
    print("Reproduced original three-model validation scores and all original test scores, decisions and metrics.")

    engine = Engine()
    revised = list(engine.config["thresholds"].values())
    for name,frame in (("validation",val),("test",test)):
        verify_predictions(frame,engine.scores(frame),f"typeprint_revised_{name}_predictions.csv",
                           revised,f"typeprint_revised_{name}_comparison.csv")
    expected = pd.read_csv(RESULTS / "typeprint_revised_test_predictions.csv")
    for i in range(len(test)):
        response = engine.infer(test.iloc[[i]])
        for model in response["models"]:
            key = model["key"]
            assert abs(model["score"]-expected.loc[i,f"{key}_score"]) < 1e-10
            assert (model["decision"] == "Accept") == bool(expected.loc[i,f"{key}_prediction"])
            if key == "hybrid":
                assert model["decision"] == expected.loc[i,"hybrid_decision"]
    print("Verified every revised test attempt in the historical benchmark scorer against the batch evaluation.")

    n = pd.read_csv(RESULTS / "typeprint_noise_robustness.csv")
    holds = [x for x in features if x.startswith("H.")]
    dds = [x for x in features if x.startswith("DD.")]
    uds = [x for x in features if x.startswith("UD.")]
    perturb = holds + dds
    noise = np.random.default_rng(2026).standard_normal((len(test),len(perturb)))
    pairs=[]
    for u in uds:
        transition=u[3:]
        matches=[k for k in holds if transition.startswith(k[2:]+".")
                 and "H."+transition[len(k)-1:] in holds]
        assert len(matches)==1
        pairs.append((u,"DD."+transition,matches[0]))
    revised_noise=[]
    for level in (0,5,10,20):
        noisy=test.copy()
        if level:
            noisy[perturb]=np.maximum(test[perturb].to_numpy()+(level/1000)*noise,0)
            for u,dd,hold in pairs:
                noisy[u]=noisy[dd]-noisy[hold]
        original=metrics(baseline(noisy),test.label.to_numpy(),thresholds)
        stored=n.loc[n["Noise SD (ms)"].eq(level)]
        np.testing.assert_allclose(original[["FAR","FRR"]],stored[["FAR","FRR"]],atol=1e-10)
        revised_metrics=metrics(engine.scores(noisy),test.label.to_numpy(),revised)
        revised_metrics.insert(0,"Noise SD (ms)",level)
        revised_noise.append(revised_metrics)
    stored_revised_noise = pd.read_csv(RESULTS / "typeprint_revised_noise_robustness.csv")
    pd.testing.assert_frame_equal(pd.concat(revised_noise, ignore_index=True), stored_revised_noise,
                                  check_exact=False, atol=1e-10)
    print("Reproduced original and revised robustness metrics.")

    for path in sorted((ROOT/"notebooks").glob("*.ipynb")):
        payload=json.loads(path.read_text())
        cells=[c for c in payload["cells"] if c["cell_type"]=="code" and "".join(c["source"]).strip()]
        for j,cell in enumerate(cells,1):
            compile("".join(cell["source"]),f"{path.name}:{j}","exec")
            assert not any(o["output_type"]=="error" for o in cell.get("outputs",[]))
        print(f"{path.name}: {len(cells)} non-empty code cells compile and saved outputs contain no errors.")


if __name__=="__main__":
    main()
