"""
Ekspor model RBFNN + Logistic Regression + preprocessor ke JSON, verifikasi
kesamaan hasil dengan scikit-learn, lalu sisipkan ke web/template.html
sehingga menjadi web/index.html (satu file, jalan di browser tanpa server).

Jalankan dari folder proyek:  python build_web.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import __main__
import model_rbf_bank_marketing as M
__main__.RBFNetwork = M.RBFNetwork           # joblib menyimpan kelas sebagai __main__.RBFNetwork
import preprocessing_bank_marketing as P
__main__.signed_log1p = P.signed_log1p

PROC, REP, WEB = Path("data/processed"), Path("reports/model"), Path("web")
THR = {"tanpa_duration": {"LR": 0.627, "RBF": 0.635},
       "dengan_duration": {"LR": 0.714, "RBF": 0.695}}
R = lambda a, n=5: np.round(np.asarray(a, dtype=float), n).tolist()


def ekspor(varian):
    pre = joblib.load(PROC / varian / "preprocessor.joblib")
    rbf = joblib.load(REP / varian / "model_RBFNetwork.joblib")
    lr = joblib.load(REP / varian / "model_LogisticRegression.joblib")
    log_sc = pre.named_transformers_["log"].named_steps["scale"]
    num_sc = pre.named_transformers_["num"]
    ohe = pre.named_transformers_["cat"]
    log_cols = P.NUMERIK_LOG + (["duration"] if varian == "dengan_duration" else [])
    return {
        "log_cols": log_cols,
        "log_mean": R(log_sc.mean_), "log_scale": R(log_sc.scale_),
        "num_mean": R(num_sc.mean_), "num_scale": R(num_sc.scale_),
        "cats": {c: list(map(str, k)) for c, k in zip(P.KATEGORIK, ohe.categories_)},
        "centers": R(rbf.centers_, 4), "gamma": rbf.gamma,
        "rbf_w": R(rbf.out_.coef_[0]), "rbf_b": float(rbf.out_.intercept_[0]),
        "lr_w": R(lr.coef_[0]), "lr_b": float(lr.intercept_[0]),
        "thr_rbf": THR[varian]["RBF"], "thr_lr": THR[varian]["LR"],
    }, pre, rbf, lr


def transform_js(spec, row):
    """Salinan logika JavaScript di numpy (untuk verifikasi paritas)."""
    x = []
    for i, c in enumerate(spec["log_cols"]):
        v = row[c]
        x.append((np.sign(v) * np.log1p(abs(v)) - spec["log_mean"][i]) / spec["log_scale"][i])
    for i, c in enumerate(["age", "day"]):
        x.append((row[c] - spec["num_mean"][i]) / spec["num_scale"][i])
    x.append(row["pernah_dihubungi"])
    for c in P.KATEGORIK:
        x += [1.0 if row[c] == k else 0.0 for k in spec["cats"][c]]
    return np.array(x)


def predict(spec, x):
    sig = lambda z: 1 / (1 + np.exp(-z))
    phi = np.exp(-spec["gamma"] * ((np.array(spec["centers"]) - x) ** 2).sum(1))
    return sig(phi @ spec["rbf_w"] + spec["rbf_b"]), sig(x @ spec["lr_w"] + spec["lr_b"])


def main():
    test = pd.read_csv(PROC / "test_raw.csv").sample(300, random_state=1)
    out = {}
    for v in THR:
        spec, pre, rbf, lr = ekspor(v)
        fitur = [c for c in test.columns if c != "y" and (v == "dengan_duration" or c != "duration")]
        Xs = pre.transform(test[fitur])
        pr_s, pl_s = rbf.predict_proba(Xs)[:, 1], lr.predict_proba(Xs)[:, 1]
        pr_j, pl_j = zip(*[predict(spec, transform_js(spec, r)) for _, r in test.iterrows()])
        d = max(np.abs(pr_s - pr_j).max(), np.abs(pl_s - pl_j).max())
        print(f"{v}: selisih maks sklearn vs ekspor = {d:.5f}")
        assert d < 5e-3, "Paritas gagal!"
        out[v] = spec
    out["metrik"] = pd.read_csv(REP / "hasil_metrik.csv").query("threshold.str.startswith('thr_tuning')") \
        [["varian", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]] \
        .round(4).to_dict("records")
    s = json.dumps(out, separators=(",", ":"))
    (WEB / "model.json").write_text(s)
    html = (WEB / "template.html").read_text(encoding="utf-8").replace("__MODEL__", s)
    (WEB / "index.html").write_text(html, encoding="utf-8")
    print(f"web/index.html dibuat ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    WEB.mkdir(exist_ok=True)
    sys.exit(main())
