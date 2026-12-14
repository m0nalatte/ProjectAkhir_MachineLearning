"""
Web app RBFNN Bank Marketing (Flask). Jalankan dari folder proyek:  python app.py
Buka http://127.0.0.1:5000
"""
import __main__
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.metrics import (average_precision_score as AP, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score as AUC, roc_curve)

import model_rbf_bank_marketing as M
import preprocessing_bank_marketing as P

__main__.RBFNetwork, __main__.signed_log1p = M.RBFNetwork, P.signed_log1p
PROC, REP = Path("data/processed"), Path("reports/model")
THR = {"tanpa_duration": {"LR": 0.627, "RBF": 0.635}, "dengan_duration": {"LR": 0.714, "RBF": 0.695}}
KOLOM = ["age", "job", "marital", "education", "housing", "loan", "contact", "month", "day",
         "balance", "campaign", "previous", "pdays_clean", "pernah_dihubungi", "poutcome", "duration"]
app, G, LAB = Flask(__name__), {}, {}


def grup(nama):
    p, n = nama.split("__", 1)
    if p == "cat":
        return n.split("_", 1)[0]
    return "pdays" if n in ("pdays_clean", "pernah_dihubungi") else n


def sapu(y, p):
    out = []
    for t in np.round(np.arange(0.02, 0.99, 0.01), 2):
        pr = p >= t
        tp, fp = int((pr & (y == 1)).sum()), int((pr & (y == 0)).sum())
        fn = int(((~pr) & (y == 1)).sum())
        out.append([float(t), tp, fp, fn, len(y) - tp - fp - fn])
    return out


def kurva(y, p):
    f, t, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    i, j = np.linspace(0, len(f) - 1, 150).astype(int), np.linspace(0, len(pr) - 1, 150).astype(int)
    return {"roc": np.c_[f[i], t[i]].round(4).tolist(), "pr": np.c_[rc[j], pr[j]].round(4).tolist(),
            "auc": float(AUC(y, p)), "ap": float(AP(y, p)), "sweep": sapu(y, p)}


def muat():
    cv_all = {}
    for v in THR:
        d = PROC / v
        pre = joblib.load(d / "preprocessor.joblib")
        rbf = joblib.load(REP / v / "model_RBFNetwork.joblib")
        lr = joblib.load(REP / v / "model_LogisticRegression.joblib")
        Xtr, Xte = np.load(d / "X_train.npy"), np.load(d / "X_test.npy")
        ytr, yte = np.load(d / "y_train.npy"), np.load(d / "y_test.npy")
        nama = (d / "feature_names.txt").read_text(encoding="utf-8").splitlines()
        gr = {}
        for i, n in enumerate(nama):
            gr.setdefault(grup(n), []).append(i)
        G[v] = dict(pre=pre, rbf=rbf, lr=lr, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, mu=Xtr.mean(0), grup=gr,
                    ev={"RBFNN": kurva(yte, rbf.predict_proba(Xte)[:, 1]),
                        "LR": kurva(yte, lr.predict_proba(Xte)[:, 1])})
        cv = pd.read_csv(REP / v / "cv_RBFNetwork.csv")
        cv_all[v] = cv.sort_values("rank_test_score").head(12)[
            [c for c in cv.columns if c.startswith("param_") or c in ("mean_train_score", "mean_test_score")]
        ].round(4).astype(str).to_dict("records")
    return cv_all


CV = muat()
METRIK = pd.read_csv(REP / "hasil_metrik.csv").query("threshold.str.startswith('thr_tuning')")[
    ["varian", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].round(4).to_dict("records")


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/meta")
def meta():
    s = G["tanpa_duration"]
    ohe = s["pre"].named_transformers_["cat"]
    return jsonify(cats={c: list(map(str, k)) for c, k in zip(P.KATEGORIK, ohe.categories_)}, thr=THR,
                   metrik=METRIK, cv=CV, gamma={v: G[v]["rbf"].gamma for v in THR},
                   n_centers={v: len(G[v]["rbf"].centers_) for v in THR},
                   eval={v: G[v]["ev"] for v in THR}, base={v: float(G[v]["yte"].mean()) for v in THR})


@app.post("/api/predict")
def predict():
    j = request.get_json()
    v = j["varian"]
    s = G[v]
    cols = [c for c in KOLOM if c != "duration" or v == "dengan_duration"]
    x = s["pre"].transform(pd.DataFrame([{c: j[c] for c in cols}]))
    rbf, w = s["rbf"], s["rbf"].out_.coef_[0]
    phi = rbf._phi(x)[0]
    p, pl = float(rbf.predict_proba(x)[0, 1]), float(s["lr"].predict_proba(x)[0, 1])
    nama = list(s["grup"])
    Xo = np.repeat(x, len(nama), 0)
    for i, g in enumerate(nama):
        Xo[i, s["grup"][g]] = s["mu"][s["grup"][g]]
    efek = p - rbf.predict_proba(Xo)[:, 1]
    top = np.argsort(-np.abs(phi * w))[:8]
    return jsonify(p=p, lr=pl, thr=THR[v],
                   faktor=sorted([{"f": g, "e": float(e)} for g, e in zip(nama, efek)], key=lambda a: -abs(a["e"]))[:10],
                   neuron=[{"id": int(k), "phi": float(phi[k]), "w": float(w[k]), "k": float(phi[k] * w[k])} for k in top],
                   aktif=int((phi > 0.3).sum()), total=len(phi), phimax=float(phi.max()), bias=float(rbf.out_.intercept_[0]))


@app.post("/api/lab")
def lab():
    j = request.get_json()
    v, s = j["varian"], G[j["varian"]]
    n, g, c = int(np.clip(j["n_centers"], 5, 300)), float(np.clip(j["gamma"], 1e-3, 0.5)), float(np.clip(j["C"], 0.01, 100))
    if (v, n, g, c) not in LAB:
        t = time.time()
        m = M.RBFNetwork(n_centers=n, gamma=g, C=c, random_state=42).fit(s["Xtr"], s["ytr"])
        dt = time.time() - t
        p, y = m.predict_proba(s["Xte"])[:, 1], s["yte"]
        pr = (p >= 0.5).astype(int)
        LAB[(v, n, g, c)] = dict(n=n, gamma=g, C=c, detik=round(dt, 1), roc_auc=float(AUC(y, p)), pr_auc=float(AP(y, p)),
                                 precision=float(precision_score(y, pr, zero_division=0)),
                                 recall=float(recall_score(y, pr)), f1=float(f1_score(y, pr)),
                                 aktif=float((m._phi(s["Xte"]) > 0.3).sum(1).mean()))
    return jsonify(LAB[(v, n, g, c)])


if __name__ == "__main__":
    app.run(port=5000)
