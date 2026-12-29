"""The task-type rule written in README.md is the one ``detect_task`` applies.

Run: python tests/test_task_rule.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from automl_agent.dataset.targets import CLASSIFICATION_MAX_DISTINCT, detect_task  # noqa: E402

CASES = [
    (["a", "b", "c"] * 10, "classification"),  # text
    ([1.5, 2.5] * 10, "classification"),  # two values, even with decimals
    ([0.5, 1.0, 2.0, 3.0], "regression"),  # a decimal point
    (list(range(20)) * 2, "classification"),  # integers, 20 distinct
    (list(range(21)) * 2, "regression"),  # integers, 21 distinct
    ([float(i) for i in range(21)], "regression"),  # whole floats count as integers
    ([float(i) for i in range(5)], "classification"),
]


def main():
    assert CLASSIFICATION_MAX_DISTINCT == 20
    for values, expected in CASES:
        got = detect_task(pd.Series(values, name="y"))
        assert got == expected, (values[:5], got, expected)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "고유값이 20개 이하일 때 classification" in readme
    assert "LLM이 응답을 거절함" in readme and "이 결과에는 LLM의 계획이 쓰이지 않았습니다" in readme
    print("test_task_rule: OK")


if __name__ == "__main__":
    main()
