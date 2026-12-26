#!/usr/bin/env python3
"""Offline unit tests (no network): python3 test_classifier.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from exoplanet_classifier import (auc_score, load_rows, metrics,
                                 stratified_split, train_logistic,
                                 train_mlp, mlp_predict, sigmoid)

# AUC sanity: perfect ranking = 1, reversed = 0
y = np.array([0, 0, 1, 1.0])
assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
assert auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0

# Metrics sanity
m = metrics(y, np.array([0.1, 0.6, 0.8, 0.9]))
assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 0, 1)

# Loader drops rows with missing features, keeps labels
csv_text = (
    "kepoi_name,kepler_name,koi_disposition,koi_period,koi_depth,"
    "koi_duration,koi_prad,koi_teq,koi_insol,koi_model_snr,koi_impact,"
    "koi_eccen,koi_steff,koi_slogg,koi_srad,koi_smass\n"
    '"K1","Kepler-1 b","CONFIRMED",10,500,3,2,800,100,50,0.2,0,5700,4.4,1,1\n'
    '"K2","","FALSE POSITIVE",1,9000,2,30,1500,900,400,1.2,0,5800,4.5,0.9,0.9\n'
    '"K3","","CONFIRMED",,,,,,,,,,,,,\n')
rows = load_rows(csv_text)
assert len(rows) == 2 and rows[0]["y"] == 1 and rows[1]["y"] == 0

# Split keeps class balance roughly and covers all rows
big = [{"y": i % 2, "x": [0.0]} for i in range(100)]
tr, te = stratified_split(big)
assert len(tr) + len(te) == 100 and len(te) == 20

# Models learn a separable toy problem
rng = np.random.default_rng(0)
X = np.vstack([rng.normal(-2, 0.5, (60, 4)), rng.normal(2, 0.5, (60, 4))])
yy = np.array([0] * 60 + [1] * 60, dtype=float)
w, b = train_logistic(X, yy)
assert metrics(yy, sigmoid(X @ w + b))["accuracy"] > 0.95
model = train_mlp(X, yy, epochs=150)
assert metrics(yy, mlp_predict(model, X))["accuracy"] > 0.95

print("ALL TESTS PASSED")
