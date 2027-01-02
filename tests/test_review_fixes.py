"""Regression tests for code review fixes.

Run: python tests/test_review_fixes.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from automl_agent.config import RunConfig  # noqa: E402
from automl_agent.dataset.pipeline import build_steps  # noqa: E402
from automl_agent.llm import client as llm_client  # noqa: E402
from automl_agent.llm.client import LLMClient, LLMUnavailable, extract_structured  # noqa: E402
from automl_agent.main import assert_resumable_data  # noqa: E402
from automl_agent.nodes.model_selection import available_ids  # noqa: E402
from automl_agent.nodes.planning import enforce_novelty  # noqa: E402
from automl_agent.privacy import (  # noqa: E402
    RawDataLeak,
    assert_clean,
    clear_private,
    register_private,
)
from automl_agent.scripts.predict import encode_batch_labels  # noqa: E402
from automl_agent.scripts.train import LogBuffer, guard_memory, run_training  # noqa: E402


def _assert_blocked(text: str) -> None:
    try:
        assert_clean(text)
    except RawDataLeak:
        return
    raise AssertionError(f"expected RawDataLeak for: {text!r}")


def test_db_url_resume_and_privacy() -> None:
    url = "postgresql+psycopg://user@db.example.com:5432/data"
    assert_resumable_data({"path": url}, "t-db")

    clear_private()
    try:
        register_private(url)
        # Bare word "data" from a network DB URL must not trigger a false positive.
        assert assert_clean("raw data summary for planning") == "raw data summary for planning"
        _assert_blocked(f"source was {url}")
    finally:
        clear_private()

    # File-backed sqlite URL and extensionless local file must still block their file names.
    clear_private()
    try:
        register_private("sqlite:///C:/secret/patients_2024.db")
        _assert_blocked("leaked patients_2024.db in prompt")
    finally:
        clear_private()

    clear_private()
    try:
        register_private("C:/secret/patients_2024")
        _assert_blocked("leaked patients_2024 in prompt")
    finally:
        clear_private()


def test_predict_int_labels_with_missing() -> None:
    schema = {"task": "classification", "classes": [0, 1]}
    series = pd.Series([0.0, 1.0, np.nan, 1.0, 2.0])
    codes, keep, counts = encode_batch_labels(series, schema)
    assert codes.tolist() == [0, 1, 1], codes.tolist()
    assert keep.tolist() == [True, True, False, True, False], keep.tolist()
    assert counts == {"missing": 1, "unknown": 1}, counts


def test_pipeline_fill_value_and_interactions_order() -> None:
    log = LogBuffer(echo=False)
    steps, _names, _applied = build_steps(
        [
            {"step": "interactions", "columns": ["a", "b"]},
            {
                "step": "impute",
                "strategy": "constant",
                "fill_value": -1,
                "groups": [{"columns": ["a"], "strategy": "constant", "fill_value": "bad"}],
            },
        ],
        ["a", "b"],
        log,
        native_nan=False,
    )
    assert [name for name, _ in steps] == ["impute"], steps
    ct = steps[0][1]
    assert ct.remainder.fill_value == -1.0
    assert ct.transformers[0][1].fill_value == 0.0

    # Without a declared impute step, interactions before missing_count must also be skipped
    # because _wrap_declared inserts auto-impute after missing_count.
    steps2, _, _ = build_steps(
        [
            {"step": "interactions", "columns": ["a", "b"]},
            {"step": "missing_count"},
        ],
        ["a", "b"],
        LogBuffer(echo=False),
        native_nan=False,
    )
    assert [name for name, _ in steps2] == ["missing_count"], steps2


def test_extract_structured_fenced_json() -> None:
    for text in (
        '```json\n{"a": 1}\n```',
        'Here is the plan:\n```JSON\n{"a": 1}\n```\nDone.',
    ):
        resp = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])
        assert extract_structured(resp) == {"a": 1}, text


def test_tool_mode_not_permanently_flipped_on_unrelated_or_failed_retry() -> None:
    import anthropic

    class FakeMessages:
        def __init__(self, errors: list[Exception]) -> None:
            self._errors = list(errors)

        def create(self, **_kwargs):
            raise self._errors.pop(0)

    def make_bad_request(msg: str) -> anthropic.BadRequestError:
        resp = SimpleNamespace(status_code=400, headers={}, request=SimpleNamespace())
        return anthropic.BadRequestError(
            msg, response=resp, body={"error": {"message": msg}}  # type: ignore[arg-type]
        )

    config = RunConfig(thread_id="t-mode", no_llm=False)
    llm_client._STRUCTURED_MODE.pop("anthropic", None)

    # 1. Unrelated BadRequestError ("prompt is too long") must not switch to tool mode.
    c = LLMClient(config)
    c._client = SimpleNamespace(messages=FakeMessages([make_bad_request("prompt is too long")]))
    try:
        c._create([{"role": "user", "content": "hi"}], system=None, max_tokens=100, schema={"type": "object"})
        raise AssertionError("expected LLMUnavailable")
    except LLMUnavailable:
        pass
    assert c._structured_mode == "output_config", c._structured_mode

    # 2. Failed tool retry must restore output_config.
    c2 = LLMClient(config)
    c2._client = SimpleNamespace(
        messages=FakeMessages([make_bad_request("unsupported output_config"), make_bad_request("still bad")])
    )
    try:
        c2._create(
            [{"role": "user", "content": "hi"}],
            system=None,
            max_tokens=100,
            schema={"type": "object"},
        )
        raise AssertionError("expected LLMUnavailable")
    except LLMUnavailable:
        pass
    assert c2._structured_mode == "output_config", c2._structured_mode


def test_guard_memory_ignores_bool_batch_size() -> None:
    x = np.zeros((10000, 100), dtype=float)
    try:
        guard_memory(x, {"memory_limit_mb": 1.0, "hyperparams": {"batch_size": True}}, LogBuffer(False))
        raise AssertionError("bool batch_size bypassed memory guard")
    except MemoryError:
        pass


def test_enforce_novelty_never_stalls_on_repeated_plans() -> None:
    for task, model, key in (
        ("classification", "hist_gbdt", "learning_rate"),
        ("classification", "logreg", "C"),
        ("classification", "svc", "C"),
        ("classification", "decision_tree", "max_depth"),
        ("regression", "ridge", "alpha"),
        ("regression", "elasticnet", "alpha"),
        ("regression", "linreg", "train_subsample"),
    ):
        history = [{"model": m, "hyperparams": {}, "plan": {}} for m in sorted(available_ids(task))]
        seen_values = set()
        first_value = None
        for idx in range(15):
            plan = {"candidate_models": [model], "hyperparams": {}}
            updated = enforce_novelty(plan, {"history": history}, task=task, seed=42)
            value = updated["hyperparams"].get(key)
            assert value is not None and value not in seen_values, (model, key, value, seen_values)
            if idx == 0:
                first_value = value
            seen_values.add(value)
            history.append({"model": model, "hyperparams": dict(updated["hyperparams"]), "plan": {}})
        # First perturbation must be gentle, not scaled by len(history).
        if model == "hist_gbdt":
            assert first_value == 0.075, first_value
        elif model in {"logreg", "svc"}:
            assert first_value == 1.7, first_value
        elif model == "decision_tree":
            assert first_value == 8, first_value
        elif model in {"ridge", "elasticnet"}:
            assert first_value == 0.5, first_value


def test_grouped_train_subsample_fast_and_intact() -> None:
    rng = np.random.default_rng(7)
    n_groups = 5000
    rows_per_group = 10
    groups = np.repeat([f"g{i:05d}" for i in range(n_groups)], rows_per_group)
    x = rng.normal(size=(n_groups * rows_per_group, 4))
    y = rng.integers(0, 2, size=n_groups * rows_per_group)
    tmp = Path(tempfile.mkdtemp())
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(4)])
    df["grp"] = groups
    df["y"] = y
    csv_path = tmp / "grouped.csv"
    df.to_csv(csv_path, index=False)
    cfg = {
        "model": "logreg",
        "hyperparams": {"train_subsample": 0.5},
        "data": {"path": str(csv_path), "target_column": "y", "group_column": "grp"},
        "metric": "f1",
        "task": "classification",
        "seed": 42,
        "bootstrap": {"resamples": 0},
    }
    started = time.perf_counter()
    log = LogBuffer(echo=False)
    run = run_training(cfg, log)
    elapsed = time.perf_counter() - started
    assert "f1" in run.metrics
    assert any("groups)" in line for line in log.lines), log.lines
    assert elapsed < 4.0, f"grouped subsample took too long: {elapsed:.2f}s"


def main() -> None:
    test_db_url_resume_and_privacy()
    test_predict_int_labels_with_missing()
    test_pipeline_fill_value_and_interactions_order()
    test_extract_structured_fenced_json()
    test_tool_mode_not_permanently_flipped_on_unrelated_or_failed_retry()
    test_guard_memory_ignores_bool_batch_size()
    test_enforce_novelty_never_stalls_on_repeated_plans()
    test_grouped_train_subsample_fast_and_intact()
    print("test_review_fixes: OK")


if __name__ == "__main__":
    main()
