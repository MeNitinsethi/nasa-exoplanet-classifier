#!/usr/bin/env python3
"""Exoplanet candidate classifier on real NASA Kepler data.

Original Unwrapping AI teaching project. Data: NASA Exoplanet Archive,
Kepler Objects of Interest (KOI) cumulative table, fetched live via the
public TAP service (no API key). The dataset is NOT redistributed here;
this script downloads it to a local data folder you choose.

Task: given measured transit + host-star features of a Kepler candidate,
predict CONFIRMED planet (1) vs FALSE POSITIVE (0).

Honesty notes baked into the design:
- CANDIDATE rows are excluded (no ground truth yet).
- koi_fpflag_* vetting flags are deliberately NOT used: they are part of
  how the label was decided, so using them would be label leakage.
- Held-out test split is stratified and never touched during training.

Models are implemented from scratch in NumPy (logistic regression and a
small MLP) so learners can read every line. No scikit-learn needed.
"""
import argparse, csv, io, json, math, os, urllib.request

TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    "select+kepoi_name,kepler_name,koi_disposition,koi_period,koi_depth,"
    "koi_duration,koi_prad,koi_teq,koi_insol,koi_model_snr,koi_impact,"
    "koi_eccen,koi_steff,koi_slogg,koi_srad,koi_smass+from+cumulative"
    "+where+koi_disposition+in+('CONFIRMED','FALSE+POSITIVE')&format=csv"
)

# feature name -> transform. Log transforms for quantities spanning
# orders of magnitude (period, depth, radius, insolation, SNR).
FEATURES = [
    ("koi_period", "log10"), ("koi_depth", "log10"),
    ("koi_duration", "log10"), ("koi_prad", "log10"),
    ("koi_teq", "log10"), ("koi_insol", "log10"),
    ("koi_model_snr", "log10"), ("koi_impact", "raw"),
    ("koi_eccen", "raw"), ("koi_steff", "raw"),
    ("koi_slogg", "raw"), ("koi_srad", "raw"), ("koi_smass", "raw"),
]


def download_csv(path):
    print(f"Downloading NASA Exoplanet Archive KOI table -> {path}")
    with urllib.request.urlopen(TAP_URL, timeout=180) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return data.decode("utf-8", "replace")


def load_rows(csv_text):
    rows = []
    for rec in csv.DictReader(io.StringIO(csv_text)):
        y = 1 if rec["koi_disposition"] == "CONFIRMED" else 0
        feats, ok = [], True
        for name, kind in FEATURES:
            try:
                v = float(rec[name])
            except (TypeError, ValueError):
                ok = False
                break
            if kind == "log10":
                if v <= 0:
                    ok = False
                    break
                v = math.log10(v)
            feats.append(v)
        if ok:
            rows.append({"id": rec["kepoi_name"],
                         "name": rec.get("kepler_name") or "",
                         "y": y, "x": feats, "raw": rec})
    return rows


def stratified_split(rows, test_frac=0.2, seed=42):
    import numpy as np
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in (0, 1):
        idx = [i for i, r in enumerate(rows) if r["y"] == label]
        rng.shuffle(idx)
        cut = int(len(idx) * (1 - test_frac))
        train += [rows[i] for i in idx[:cut]]
        test += [rows[i] for i in idx[cut:]]
    rng.shuffle(train); rng.shuffle(test)
    return train, test


def xy(rows):
    import numpy as np
    return (np.array([r["x"] for r in rows], dtype=np.float64),
            np.array([r["y"] for r in rows], dtype=np.float64))


def sigmoid(z):
    return 1.0 / (1.0 + np_exp(-np_clip(z)))


def np_exp(z):
    import numpy as np
    return np.exp(z)


def np_clip(z):
    import numpy as np
    return np.clip(z, -30, 30)


def train_logistic(X, y, epochs=300, lr=0.5, l2=1e-4):
    import numpy as np
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b


def train_mlp(X, y, hidden=32, epochs=250, lr=0.05, seed=7, l2=1e-4):
    """One hidden layer, tanh, full-batch Adam-free SGD with momentum."""
    import numpy as np
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, math.sqrt(2 / X.shape[1]), (X.shape[1], hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(2 / hidden), (hidden, 1))
    b2 = np.zeros(1)
    vel = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    Y = y.reshape(-1, 1)
    for epoch in range(epochs):
        H = np.tanh(X @ W1 + b1)
        p = sigmoid(H @ W2 + b2)
        dZ = (p - Y) / len(y)
        dW2 = H.T @ dZ + l2 * W2; db2 = dZ.sum(0)
        dH = (dZ @ W2.T) * (1 - H ** 2)
        dW1 = X.T @ dH + l2 * W1; db1 = dH.sum(0)
        step = lr * (0.5 ** (epoch // 100))
        for i, (param, grad) in enumerate(
                zip((W1, b1, W2, b2), (dW1, db1, dW2, db2))):
            vel[i] = 0.9 * vel[i] - step * grad
            param += vel[i]
    return W1, b1, W2, b2


def mlp_predict(model, X):
    import numpy as np
    W1, b1, W2, b2 = model
    return sigmoid(np.tanh(X @ W1 + b1) @ W2 + b2).ravel()


def auc_score(y, p):
    """Rank-based AUC (Mann-Whitney), no sklearn."""
    import numpy as np
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def metrics(y, p, thresh=0.5):
    pred = (p >= thresh).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "auc": auc_score(y, p),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": int(len(y)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/nasa-exo/koi.csv",
                    help="where the downloaded NASA CSV lives (not shipped)")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "outputs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.data)), exist_ok=True)

    if os.path.exists(args.data):
        text = open(args.data, encoding="utf-8", errors="replace").read()
    else:
        text = download_csv(args.data)
    rows = load_rows(text)
    n_pos = sum(r["y"] for r in rows)
    print(f"Usable labelled candidates: {len(rows)} "
          f"({n_pos} CONFIRMED, {len(rows) - n_pos} FALSE POSITIVE)")

    train, test = stratified_split(rows)
    Xtr, ytr = xy(train); Xte, yte = xy(test)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd

    w, b = train_logistic(Xtr, ytr)
    p_log = sigmoid(Xte @ w + b)
    m_log = metrics(yte, p_log)

    model = train_mlp(Xtr, ytr)
    p_mlp = mlp_predict(model, Xte)
    m_mlp = metrics(yte, p_mlp)

    for name, m in (("logistic", m_log), ("mlp", m_mlp)):
        print(f"{name:9s} acc={m['accuracy']:.3f} auc={m['auc']:.3f} "
              f"prec={m['precision']:.3f} rec={m['recall']:.3f} "
              f"tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']}")

    best = "mlp" if m_mlp["auc"] >= m_log["auc"] else "logistic"
    p_best = p_mlp if best == "mlp" else p_log
    result = {
        "dataset": "NASA Exoplanet Archive KOI cumulative table (Kepler)",
        "rows_total_labelled": len(rows), "confirmed": n_pos,
        "false_positive": len(rows) - n_pos,
        "train_n": len(train), "test_n": len(test),
        "features": [f for f, _ in FEATURES],
        "logistic": m_log, "mlp": m_mlp, "best_model": best,
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)

    # Save a small set of real held-out examples for the visual/guide:
    # confident correct, plus honest mistakes.
    examples = []
    order = sorted(range(len(test)), key=lambda i: -abs(p_best[i] - 0.5))
    picked = {"correct_pos": 0, "correct_neg": 0, "wrong": 0}
    for i in order:
        r, p = test[i], float(p_best[i])
        pred = int(p >= 0.5)
        kind = ("wrong" if pred != r["y"] else
                "correct_pos" if r["y"] == 1 else "correct_neg")
        if picked[kind] >= (2 if kind == "wrong" else 3):
            continue
        picked[kind] += 1
        examples.append({
            "id": r["id"], "name": r["name"], "truth": int(r["y"]),
            "prob_planet": round(p, 4), "kind": kind,
            "period_days": float(r["raw"]["koi_period"]),
            "depth_ppm": float(r["raw"]["koi_depth"]),
            "duration_hr": float(r["raw"]["koi_duration"]),
            "radius_earth": float(r["raw"]["koi_prad"]),
            "snr": float(r["raw"]["koi_model_snr"]),
            "teq_k": float(r["raw"]["koi_teq"]),
        })
        if sum(picked.values()) >= 8:
            break
    with open(os.path.join(args.out, "examples.json"), "w") as f:
        json.dump(examples, f, indent=2)
    # ROC points for plotting
    import numpy as np
    pts = []
    for t in np.linspace(0, 1, 101):
        pred = (p_best >= t).astype(int)
        tpr = float(((pred == 1) & (yte == 1)).sum() / max((yte == 1).sum(), 1))
        fpr = float(((pred == 1) & (yte == 0)).sum() / max((yte == 0).sum(), 1))
        pts.append([round(fpr, 4), round(tpr, 4)])
    with open(os.path.join(args.out, "roc.json"), "w") as f:
        json.dump(pts, f)
    print("Wrote metrics.json, examples.json, roc.json to", args.out)


if __name__ == "__main__":
    main()
