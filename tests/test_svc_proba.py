"""Binary svc always gives probabilities; an ok result without the goal metric is flagged.

Run: python tests/test_svc_proba.py
"""

import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from automl_agent.config import RunConfig  # noqa: E402
from automl_agent.main import initial_state  # noqa: E402
from automl_agent.nodes import training as training_node  # noqa: E402
from automl_agent.nodes.critic import heuristic_verdict  # noqa: E402
from automl_agent.scripts.train import LogBuffer, build_estimator  # noqa: E402
from automl_agent.state import GOAL_METRIC_MISSING  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4))
    y = (x[:, 0] > 0).astype(int)

    # 1. binary: calibrated wrapper, LLM's probability ignored, no deprecation warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model, applied, dropped = build_estimator(
            "svc", {"probability": True, "C": 2.0}, 42, LogBuffer(), labels=[0, 1]
        )
        model.fit(x, y)
    final = model.steps[-1][1]
    assert type(final).__name__ == "CalibratedSVC" and final.ensemble is False, final
    assert final.estimator.probability is not True and final.estimator.C == 2.0
    assert "probability" in dropped and "probability" not in applied, (applied, dropped)
    proba = model.predict_proba(x)[:, 1]
    assert proba.shape == (120,) and proba.min() >= 0 and proba.max() <= 1

    # 2. multiclass: plain SVC (macro F1 needs no probabilities)
    model3, _, _ = build_estimator("svc", {}, 42, LogBuffer(), labels=[0, 1, 2])
    assert type(model3.steps[-1][1]).__name__ == "SVC"

    # 3. training node: status ok but no goal metric -> GoalMetricMissing
    tmp = Path(tempfile.mkdtemp())
    config = RunConfig(thread_id="t", artifacts_root=tmp, no_llm=True)
    card = json.loads((ROOT / "examples" / "dataset_card.json").read_text(encoding="utf-8"))
    state = initial_state(card, config)
    state.update({"iteration": 1, "model": "svc", "plan": {}, "goal": {"metric": "roc_auc"}})

    def fake_run(command, *, timeout, label):
        del timeout, label
        out = Path(command[command.index("--out") + 1])
        out.write_text(json.dumps({"status": "ok", "metrics": {"f1": 0.8}}), encoding="utf-8")
        return 0, ""

    training_node.run_fixed_script = fake_run
    result = training_node.training(state, config=config)["result"]
    assert result["status"] == "ok" and result["error_type"] == GOAL_METRIC_MISSING, result

    # 4. critic hears about it instead of reading it as a weak score
    state["result"] = result
    verdict = heuristic_verdict(state, config)
    assert verdict["failure_type"] == "wrong_model_family", verdict
    assert GOAL_METRIC_MISSING in verdict["evidence"], verdict
    print("test_svc_proba: OK")


if __name__ == "__main__":
    main()
