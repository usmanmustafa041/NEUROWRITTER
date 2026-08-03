"""Train NeuroWriter's demonstration 1D CNN on reproducible synthetic EEG features.

This artifact verifies the training/inference integration only. It is not clinical data.
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def dataset(samples: int = 2400, features: int = 12, seed: int = 41):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, samples).astype(np.float64)
    x = rng.normal(0.9, 0.22, (samples, features))
    # Synthetic seizure class: locally elevated RMS/line length/peak feature clusters.
    for i in np.where(y == 1)[0]:
        start = rng.integers(0, features - 3)
        x[i, start:start + 3] += rng.normal(1.35, 0.18, 3)
        x[i] += rng.normal(0.18, 0.07, features)
    x = np.clip(x, 0.02, None)
    order = rng.permutation(samples)
    return x[order], y[order]


def forward(x, cw, cb, dw, db):
    windows = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1)
    z = np.einsum("nlk,fk->nlf", windows, cw) + cb
    activation = np.maximum(0, z)
    pooled = activation.mean(axis=1)
    logits = np.clip(pooled @ dw + db, -20, 20)
    probability = 1 / (1 + np.exp(-logits))
    return windows, z, activation, pooled, probability


def metrics(y, p):
    prediction = p >= .5
    accuracy = float(np.mean(prediction == y))
    tp = np.sum(prediction & (y == 1)); fp = np.sum(prediction & (y == 0)); fn = np.sum(~prediction & (y == 1))
    precision = float(tp / max(tp + fp, 1)); recall = float(tp / max(tp + fn, 1))
    return {"accuracy": accuracy, "precision": precision, "recall": recall}


def train():
    x, y = dataset()
    split = 1900
    train_x, test_x, train_y, test_y = x[:split], x[split:], y[:split], y[split:]
    rng = np.random.default_rng(19)
    filters = 10
    cw = rng.normal(0, .16, (filters, 3)); cb = np.zeros(filters)
    dw = rng.normal(0, .12, filters); db = 0.0
    params = [cw, cb, dw]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    mdb = vdb = 0.0
    lr = .018
    for step in range(1, 1201):
        windows, z, activation, pooled, p = forward(train_x, cw, cb, dw, db)
        dlogit = (p - train_y) / len(train_y)
        gdw = pooled.T @ dlogit; gdb = float(dlogit.sum())
        dpool = dlogit[:, None] * dw[None, :]
        dz = np.repeat((dpool / activation.shape[1])[:, None, :], activation.shape[1], axis=1) * (z > 0)
        gcw = np.einsum("nlf,nlk->fk", dz, windows); gcb = dz.sum(axis=(0, 1))
        for idx, (param, grad) in enumerate(zip(params, [gcw, gcb, gdw])):
            m[idx] = .9*m[idx] + .1*grad; v[idx] = .999*v[idx] + .001*grad*grad
            param -= lr*(m[idx]/(1-.9**step))/(np.sqrt(v[idx]/(1-.999**step))+1e-8)
        mdb=.9*mdb+.1*gdb; vdb=.999*vdb+.001*gdb*gdb
        db -= lr*(mdb/(1-.9**step))/(np.sqrt(vdb/(1-.999**step))+1e-8)
    _, _, _, _, probability = forward(test_x, cw, cb, dw, db)
    result = metrics(test_y, probability)
    MODEL_DIR.mkdir(exist_ok=True)
    np.savez(MODEL_DIR / "synthetic_cnn.npz", conv_w=cw, conv_b=cb, dense_w=dw, dense_b=np.array([db]))
    metadata = {"model": "1D CNN", "training_source": "synthetic EEG-like features", "train_samples": split,
                "test_samples": len(test_y), "seed": 41, **result,
                "warning": "Demonstration model only; not clinically validated."}
    (MODEL_DIR / "synthetic_cnn.metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    train()
