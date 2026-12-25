"""Run ONCE in Colab (needs torch + scikit-learn): converts the trained PyTorch model and the sklearn pickle
into files the Streamlit app can load without torch/sklearn.

    python export_app_artifacts.py "/content/drive/MyDrive/Mini Project /PART_3/streamlit_app/data"

Reads : mlp_best.pt, mlp_config.json, thresholds.json, preprocessors.pkl, feature_names.json, label_names.json
Writes: mlp_numpy.npz, app_config.json   (same folder)
"""
import json, sys
import numpy as np

BN_EPS = 1e-5     # PyTorch BatchNorm1d default


def fold_state_dict(sd, n_hidden):
    """sd: {name: numpy array} of an nn.Sequential built as [Linear, BatchNorm, ReLU, Dropout] * n_hidden + [Linear].
    Returns dict W0,b0,...,Wn,bn with every BatchNorm folded into its Linear layer (eval mode)."""
    out = {}
    for i in range(n_hidden):
        lin, bn = 4 * i, 4 * i + 1
        W, b = sd[f"{lin}.weight"].astype("float64"), sd[f"{lin}.bias"].astype("float64")
        g, be = sd[f"{bn}.weight"].astype("float64"), sd[f"{bn}.bias"].astype("float64")
        m, v = sd[f"{bn}.running_mean"].astype("float64"), sd[f"{bn}.running_var"].astype("float64")
        s = g / np.sqrt(v + BN_EPS)
        out[f"W{i}"] = (W * s[:, None]).astype("float32")
        out[f"b{i}"] = ((b - m) * s + be).astype("float32")
    last = 4 * n_hidden
    out[f"W{n_hidden}"] = sd[f"{last}.weight"].astype("float32")
    out[f"b{n_hidden}"] = sd[f"{last}.bias"].astype("float32")
    out["n_layers"] = np.array(n_hidden + 1)
    return out


def numpy_forward(arrs, X):
    n = int(arrs["n_layers"]) - 1
    h = X.astype("float32")
    for i in range(n):
        h = np.maximum(h @ arrs[f"W{i}"].T + arrs[f"b{i}"], 0.0)
    return 1.0 / (1.0 + np.exp(-(h @ arrs[f"W{n}"].T + arrs[f"b{n}"])))


if __name__ == "__main__":
    import joblib, torch, torch.nn as nn
    D = sys.argv[1] if len(sys.argv) > 1 else "data"
    cfg = json.load(open(f"{D}/mlp_config.json")); hidden, p = cfg["hidden"], cfg["dropout"]
    feat, labs = json.load(open(f"{D}/feature_names.json")), json.load(open(f"{D}/label_names.json"))
    pp = joblib.load(f"{D}/preprocessors.pkl")
    sd_t = torch.load(f"{D}/mlp_best.pt", map_location="cpu")

    layers, d = [], len(feat)                                   # rebuild the exact training architecture
    for k in hidden:
        layers += [nn.Linear(d, k), nn.BatchNorm1d(k), nn.ReLU(), nn.Dropout(p)]; d = k
    layers.append(nn.Linear(d, len(labs)))
    model = nn.Sequential(*layers); model.load_state_dict(sd_t); model.eval()

    arrs = fold_state_dict({k: v.numpy() for k, v in sd_t.items()}, len(hidden))

    rng = np.random.RandomState(0)                              # verify against PyTorch before saving anything
    Xr = (rng.rand(500, len(feat)) < 0.01).astype("float32"); Xr[:, :2] = rng.randn(500, 2); Xr[:, 2] = 0; Xr[:, 3] = 1
    with torch.no_grad():
        ref = torch.sigmoid(model(torch.tensor(Xr))).numpy()
    diff = float(np.abs(numpy_forward(arrs, Xr) - ref).max())
    assert diff < 1e-4, f"NumPy and PyTorch outputs differ by {diff}: do not deploy"
    print(f"Verified: max |NumPy - PyTorch| = {diff:.2e}")

    np.savez_compressed(f"{D}/mlp_numpy.npz", **arrs)
    sc = pp["scaler"]
    app_cfg = {"drug_vocab": list(pp["drug_vocab"]), "labels": list(labs), "sex_classes": list(pp["sex_classes"]),
               "scaler_mean": [float(x) for x in sc.mean_], "scaler_scale": [float(x) for x in sc.scale_],
               "global_threshold": float(json.load(open(f"{D}/thresholds.json"))["global_threshold"]),
               "age_default": 59.0, "hidden": list(hidden), "dropout": p}
    json.dump(app_cfg, open(f"{D}/app_config.json", "w"))
    print("Saved mlp_numpy.npz and app_config.json in", D)
