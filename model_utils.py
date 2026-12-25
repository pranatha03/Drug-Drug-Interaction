"""Pure-NumPy inference for the trained MLP (no PyTorch needed at deploy time).

The weights file is produced by scripts/export_app_artifacts.py, which folds each BatchNorm layer into the
preceding Linear layer, so inference is: relu(x @ W.T + b) ... then sigmoid(x @ W.T + b).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"


class Predictor:
    def __init__(self, cfg, layers):
        self.cfg, self.layers = cfg, layers
        self.drug_vocab, self.labels = cfg["drug_vocab"], cfg["labels"]
        self.threshold = float(cfg["global_threshold"])
        self._drug_idx = {d: i for i, d in enumerate(self.drug_vocab)}
        self._mean, self._scale = np.array(cfg["scaler_mean"]), np.array(cfg["scaler_scale"])

    @classmethod
    def load(cls, data=DATA):
        cfg = json.load(open(Path(data) / "app_config.json"))
        w = np.load(Path(data) / "mlp_numpy.npz")
        layers = [(w[f"W{i}"], w[f"b{i}"]) for i in range(int(w["n_layers"]))]
        return cls(cfg, layers)

    def build_features(self, drugs, age, sex="UNK", age_missing=0):
        """Same column order as Person 1's X matrix: age, n_drugs, age_missing, sex F/M/UNK, then multi-hot drugs."""
        known = sorted({d.strip().upper() for d in drugs if d.strip().upper() in self._drug_idx})
        num = (np.array([age, len(known)], dtype="float64") - self._mean) / self._scale
        sex_oh = [1.0 if sex == c else 0.0 for c in self.cfg["sex_classes"]]
        drug_vec = np.zeros(len(self.drug_vocab), dtype="float32")
        for d in known:
            drug_vec[self._drug_idx[d]] = 1.0
        return np.hstack([num, [age_missing], sex_oh, drug_vec]).astype("float32"), known

    def proba(self, X):
        h = np.atleast_2d(X).astype("float32")
        for W, b in self.layers[:-1]:
            h = np.maximum(h @ W.T + b, 0.0)
        W, b = self.layers[-1]
        return 1.0 / (1.0 + np.exp(-(h @ W.T + b)))

    def predict_reactions(self, drugs, age=None, sex="UNK"):
        """All reaction probabilities as a Series sorted high -> low. age=None means 'unknown'."""
        age_missing = 0
        if age is None:
            age, age_missing = float(self.cfg.get("age_default", 59.0)), 1       # dataset median, flagged as missing
        x, known = self.build_features(drugs, age, sex, age_missing)
        if len(known) < 2:
            raise ValueError("Need at least 2 drugs from the model's vocabulary.")
        return pd.Series(self.proba(x)[0], index=self.labels).sort_values(ascending=False)
