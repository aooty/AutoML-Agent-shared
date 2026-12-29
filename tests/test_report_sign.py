"""The template report writes `<=` for minimised metrics and `>=` for the rest.

Run: python tests/test_report_sign.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from automl_agent.config import RunConfig  # noqa: E402
from automl_agent.nodes.report import fallback_report  # noqa: E402


def goal_line(metric):
    config = RunConfig(thread_id="t", metric=metric, goal_mode="fixed", threshold=0.5, no_llm=True)
    state = {"goal": {"metric": metric, "threshold": 0.5}, "iteration": 1}
    text = fallback_report(state, config, "max_iterations", False, [])
    return next(line for line in text.splitlines() if line.startswith("목표 `"))


def main():
    for metric in ("mae", "rmse"):
        assert f"`{metric} <= 0.5`" in goal_line(metric), goal_line(metric)
    for metric in ("roc_auc", "f1"):
        assert f"`{metric} >= 0.5`" in goal_line(metric), goal_line(metric)
    print("test_report_sign: OK")


if __name__ == "__main__":
    main()
