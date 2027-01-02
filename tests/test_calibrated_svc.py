"""Binary svc: SVC labels (class_weight still acts), calibrated probabilities, loadable elsewhere.

Run: python tests/test_calibrated_svc.py
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from automl_agent.scripts.train import LogBuffer, build_estimator  # noqa: E402


def rare_data(n, seed):
    """About 10% positives that overlap the majority, so the probability argmax rarely says 1."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = (x[:, 0] + 0.8 * x[:, 1] + rng.normal(scale=1.0, size=n) > 2.2).astype(int)
    return x, y


def main():
    x, y = rare_data(1500, 0)
    x_test, y_test = rare_data(1500, 1)
    assert 0.07 < y.mean() < 0.13, y.mean()

    model, applied, _ = build_estimator("svc", {"class_weight": "balanced"}, 42, LogBuffer(), labels=[0, 1])
    assert applied == {"class_weight": "balanced"}
    name, wrapped = model.steps[-1]
    assert type(wrapped).__name__ == "CalibratedSVC" and wrapped.ensemble is False
    plain = clone(model)
    plain.steps[-1] = (name, clone(wrapped.estimator))  # the same SVC, unwrapped
    old = clone(model)
    old.steps[-1] = (name, CalibratedClassifierCV(clone(wrapped.estimator), ensemble=False))
    for pipe in (model, plain, old):
        pipe.fit(x, y)

    # 1. labels equal the unwrapped SVC's on every row
    labels, ref = model.predict(x_test), plain.predict(x_test)
    assert (labels == ref).all(), int((labels != ref).sum())
    f1_new, f1_old = f1_score(y_test, labels), f1_score(y_test, old.predict(x_test))
    print(f"F1 rare class: CalibratedSVC {f1_new:.3f} = SVC {f1_score(y_test, ref):.3f}, "
          f"CalibratedClassifierCV.predict {f1_old:.3f}")
    assert f1_new > f1_old

    # 2. calibrated probabilities, and roc_auc from them
    proba = model.predict_proba(x_test)
    assert proba.shape == (len(y_test), 2) and np.allclose(proba.sum(axis=1), 1)
    auc = roc_auc_score(y_test, proba[:, 1])
    assert 0.5 < auc <= 1, auc
    print(f"roc_auc {auc:.3f}")

    # 3. the real scripts, each its own process: train.py saves, predict.py loads and predicts
    tmp = Path(tempfile.mkdtemp())
    cols = [f"x{i}" for i in range(4)]
    pd.DataFrame(x, columns=cols).assign(y=y).to_csv(tmp / "train.csv", index=False)
    pd.DataFrame(x_test, columns=cols).to_csv(tmp / "test.csv", index=False)
    cfg = {
        "model": "svc",
        "hyperparams": {"class_weight": "balanced"},
        "preprocessing": {"impute": "median", "scale": True},
        "data": {"path": str(tmp / "train.csv"), "target_column": "y"},
        "metric": "roc_auc",
        "task": "classification",
        "seed": 42,
    }
    (tmp / "train_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    py = [sys.executable, "-m"]
    subprocess.run([*py, "automl_agent.scripts.train", "--config", str(tmp / "train_config.json"),
                    "--out", str(tmp / "result.json")], check=True, capture_output=True, cwd=ROOT)
    result = json.loads((tmp / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "ok" and "roc_auc" in result["metrics"], result.get("error_type")
    subprocess.run([*py, "automl_agent.scripts.predict", "--model", str(tmp / "model.joblib"),
                    "--schema", str(tmp / "feature_schema.json"), "--data", str(tmp / "test.csv"),
                    "--out", str(tmp / "pred.csv"), "--report", str(tmp / "report.json")],
                   check=True, capture_output=True, cwd=ROOT)
    pred = pd.read_csv(tmp / "pred.csv")
    assert len(pred) == len(y_test) and any(c.startswith("proba_") for c in pred.columns), list(pred.columns)
    # Plain joblib in a fresh process, no test code imported: the class must resolve by module name.
    probe = ("import joblib, numpy as np, sys; m = joblib.load(sys.argv[1]); x = np.loadtxt(sys.argv[2], "
             "delimiter=',', skiprows=1); print(type(m.steps[-1][1]).__module__, len(m.predict(x)), "
             "m.predict_proba(x).shape)")
    probe_env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run(
        [sys.executable, "-c", probe, str(tmp / "model.joblib"), str(tmp / "test.csv")],
        check=True,
        capture_output=True,
        text=True,
        cwd=tmp,
        env=probe_env,
    ).stdout.split()
    assert out[0] == "automl_agent.estimators" and out[1] == str(len(y_test)), out
    print("saved model in another process:", " ".join(out))
    print("test_calibrated_svc: OK")


if __name__ == "__main__":
    main()
