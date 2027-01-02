"""Card ablation: how much of the card the LLM nodes see. Code that runs the loop always reads the full card.

``AUTOML_CARD_VIEW`` (read per call, so a child process inherits it):

* ``full`` (default) — the card, its caveats and the goal as they are.
* ``no_baseline`` — the card without ``baseline``; the goal keeps its metric and direction but loses its
  threshold and ``reference``, which give the baseline back.
* ``schema`` — column names, dtypes and kinds, the task, the target and the row and feature counts. No
  statistics, no profiler caveats, no baseline; the goal as under ``no_baseline``. The operator's own
  ``--caveat`` lines stay in every view: they are instructions, not statistics.
"""

from __future__ import annotations

import os
from typing import Any

from .dataset.caveats import OPERATOR_CAVEATS_KEY, card_operator_caveats, describe_caveats

CARD_VIEW_ENV = "AUTOML_CARD_VIEW"
CARD_VIEWS = ("full", "no_baseline", "schema")
HIDDEN = "제공되지 않음"
GOAL_KEYS = ("metric", "direction", "substituted_from")
# Critic's frame is "explain the miss"; without a bar it needs another yardstick.
CRITIC_NO_GOAL = (
    "목표값이 없으므로 목표와의 거리 대신 학습·검증 점수 차이와 이전 시도 대비 변화로 진단하십시오."
)

SCHEMA_KEYS = ("name", "task", "target_column", "n_rows", "n_features", "n_classes", OPERATOR_CAVEATS_KEY)
SCHEMA_FEATURE_KEYS = ("name", "dtype", "kind", "usable_by_executor")


def card_view() -> str:
    """card_view | The view this process runs under; an unknown value is refused, not guessed."""
    view = os.environ.get(CARD_VIEW_ENV, "full")
    if view not in CARD_VIEWS:
        raise ValueError(f"{CARD_VIEW_ENV}={view!r}: expected one of {', '.join(CARD_VIEWS)}")
    return view


def view_card(card: dict[str, Any]) -> dict[str, Any]:
    """view_card | The card as a prompt shows it under the current view."""
    view = card_view()
    if view == "full":
        return card
    if view == "no_baseline":
        return {key: value for key, value in card.items() if key != "baseline"}
    out = {key: card[key] for key in SCHEMA_KEYS if key in card}
    out["features"] = [
        {key: column[key] for key in SCHEMA_FEATURE_KEYS if key in column}
        for column in card.get("features") or []
        if isinstance(column, dict)
    ]
    return out


def view_goal(goal: dict[str, Any]) -> dict[str, Any]:
    """view_goal | The goal; a reduced view keeps what to optimise, not the bar or the baseline behind it."""
    if card_view() == "full":
        return goal
    return {key: goal[key] for key in GOAL_KEYS if key in goal}


def view_goal_note(goal: dict[str, Any], note: str) -> str:
    """view_goal_note | The goal sentence; a reduced view gives the metric, the direction and "no bar"."""
    if card_view() == "full":
        return note
    verb = "최소화" if str(goal.get("direction")) == "minimize" else "최대화"
    return f"{goal.get('metric', 'metric')}를 {verb}합니다. 목표값은 제공되지 않습니다."


def view_caveats(card: dict[str, Any]) -> str:
    """view_caveats | The card's caveat block; ``schema`` keeps only the operator's lines (machine ones quote
    column statistics). A card that never recorded which lines were the operator's shows none there."""
    if card_view() != "schema":
        return describe_caveats(card)
    operator = card_operator_caveats(card)
    return "\n".join(f"- {item}" for item in operator) if operator else HIDDEN


if __name__ == "__main__":
    demo = {"name": "y-prediction", "task": "binary_classification", "target_column": "y", "n_rows": 10,
            "baseline": {"scores": {"f1": 0.5}}, "class_balance": [0.5, 0.5],
            "features": [{"name": "a", "dtype": "float64", "kind": "continuous", "skew": "high"}]}
    for v in CARD_VIEWS:
        os.environ[CARD_VIEW_ENV] = v
        full_goal = {"metric": "roc_auc", "direction": "maximize", "threshold": 0.6,
                     "reference": {"baseline": 0.5}}
        shown, goal = view_card(demo), view_goal(full_goal)
        assert ("baseline" in shown) == (v == "full") and (goal == full_goal) == (v == "full")
        assert goal["metric"] == "roc_auc" and goal["direction"] == "maximize"
        note = view_goal_note(full_goal, "auto 모드 — roc_auc 0.6 이상")
        hidden = "roc_auc를 최대화합니다. 목표값은 제공되지 않습니다."
        assert note == ("auto 모드 — roc_auc 0.6 이상" if v == "full" else hidden)
        assert ("skew" in shown["features"][0]) == (v != "schema")
        assert ("class_balance" in shown) == (v != "schema")
        mixed = {"caveats": ["op line", "machine line"], "operator_caveats": ["op line"]}
        assert ("machine line" in view_caveats(mixed)) == (v != "schema") and "op line" in view_caveats(mixed)
        assert (view_caveats({"caveats": ["old line"]}) == HIDDEN) == (v == "schema")
        assert view_card({**demo, **mixed}).get("operator_caveats") == ["op line"]
    os.environ[CARD_VIEW_ENV] = "bogus"
    try:
        card_view()
        raise AssertionError("bogus view accepted")
    except ValueError:
        pass
    print("card_view OK")
