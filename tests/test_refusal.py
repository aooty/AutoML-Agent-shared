"""A refusal ends the call at once, the node falls back to rules, and history/report say so.

Run: python tests/test_refusal.py   (no network: ``LLMClient._create`` is replaced)
"""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from automl_agent.config import RunConfig  # noqa: E402
from automl_agent.llm import client  # noqa: E402
from automl_agent.main import initial_state  # noqa: E402
from automl_agent.nodes import report as report_node  # noqa: E402
from automl_agent.nodes.planning import planning  # noqa: E402

calls = []


def fake_create(stop_reason):
    def _create(_self, _messages, **_):
        calls.append(stop_reason)
        return SimpleNamespace(content=[], stop_reason=stop_reason, usage=None)

    return _create


def main():
    tmp = Path(tempfile.mkdtemp())
    config = RunConfig(thread_id="t", artifacts_root=tmp)
    assert config.use_llm

    # 1. refusal: one request, no correction retry, rules take over
    client.LLMClient._create = fake_create("refusal")
    card = json.loads((ROOT / "examples" / "dataset_card.json").read_text(encoding="utf-8"))
    state = initial_state(card, config)
    out = planning(state, config=config)
    assert calls == ["refusal"], calls
    assert out["plan"]["source"] == "fallback"
    assert out["llm_fallbacks"] == [{"iteration": 1, "stage": "planning", "reason": "refusal"}]

    # 2. no JSON twice: two requests, kind "format"
    calls.clear()
    client.LLMClient._create = fake_create("end_turn")
    out2 = planning(state, config=config)
    assert calls == ["end_turn", "end_turn"], calls
    assert out2["llm_fallbacks"][0]["reason"] == "format"

    # 3. report: header line at the top, refusals counted in history.json
    client.LLMClient._create = fake_create("refusal")
    state.update(out)
    state.update({"model": "random_forest", "selection_source": "fallback"})
    state["llm_fallbacks"] = [
        *out["llm_fallbacks"],
        {"iteration": 1, "stage": "model_selection", "reason": "api"},
    ]
    result = report_node.report(state, config=config)
    head = result["report"].splitlines()[0]
    assert head.startswith("> 규칙 기반으로 실행된 반복: 1회 중 1회"), head
    assert "거절 1회" in head and "API 오류 1회" in head and report_node.NO_LLM_PLAN in head, head
    saved = json.loads((config.run_dir / "history.json").read_text(encoding="utf-8"))
    assert saved["llm_refusals"]["count"] == 2, saved["llm_refusals"]  # planning + report
    assert [s["stage"] for s in saved["llm_refusals"]["stages"]] == ["planning", "report"]
    # Records hold only iteration/stage/reason: no data values, no paths.
    for item in saved["llm_fallbacks"]:
        assert set(item) == {"iteration", "stage", "reason"}, item

    # 4. an LLM-planned iteration gives no header
    llm_row = [{"iteration": 1, "plan_source": "llm", "selection_source": "llm"}]
    assert report_node.describe_rule_iterations(llm_row, [], True) == ""
    print("test_refusal: OK")


if __name__ == "__main__":
    main()
