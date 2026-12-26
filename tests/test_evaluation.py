"""Offline tests of the laboratory assistant and the evaluation code of class 5.

No language model is called: `ScriptedModel` plays fixed steps and the judge's client is a
stub. The tests that go through ADK's evaluation module need `google-adk[eval]` and are
skipped without it.
"""

import asyncio
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import types
from sklearn.metrics import cohen_kappa_score

CLASS_DIR = Path(__file__).resolve().parents[1] / "Class-5-Evaluation"
sys.path.insert(0, str(CLASS_DIR))

from lab_assistant import agent, evaluation, judge, stats  # noqa: E402
from lab_assistant.evaluation import ToolCall, run_agent  # noqa: E402
from lab_assistant.scripted_model import FAULTS, Behaviour, scripted_agent  # noqa: E402

EVAL_SET = CLASS_DIR / "lab_assistant" / "eval" / "lab_questions.test.json"
QUESTION = "What is the mass in grams of a solid copper sphere 1.5 cm in diameter?"
A, B, C = (ToolCall.of(name) for name in "abc")


def run(behaviour: Behaviour, question: str = QUESTION) -> evaluation.RunRecord:
    return asyncio.run(run_agent(scripted_agent(behaviour), question))


def test_tools():
    assert agent.sphere_mass(1.0, 2.0)["mass_g"] == pytest.approx(4 * math.pi / 3, abs=1e-4)
    assert agent.cube_mass(2.0, 3.0) == {"mass_g": 54.0}
    assert agent.get_density(" Iron ") == {"density_g_cm3": 7.87}
    assert "error" in agent.get_density("wood")
    assert "error" in agent.sphere_mass(-1.0, 2.0)


def test_live_agent_uses_the_current_model():
    agents = [agent.root_agent, *agent.root_agent.sub_agents]
    assert [a.name for a in agents] == ["lab_coordinator", "materials_agent", "mechanics_agent"]
    assert {a.model for a in agents} == {"gemini-3.8-flash"}


def test_eval_set_agrees_with_the_tools_and_the_correct_agent():
    cases = json.loads(EVAL_SET.read_text())["eval_cases"]
    assert len(cases) == 3
    for case in cases:
        turn = case["conversation"][0]
        record = run(Behaviour.CORRECT, turn["user_content"]["parts"][0]["text"])
        assert record.answer == turn["final_response"]["parts"][0]["text"]
        expected = [ToolCall.of(c["name"], **c["args"]) for c in turn["intermediate_data"]["tool_uses"]]
        assert list(record.calls) == expected


@pytest.mark.parametrize("behaviour", FAULTS)
def test_every_fault_is_caught_by_the_trajectory_or_the_answer(behaviour):
    reference, faulty = run(Behaviour.CORRECT), run(behaviour)
    trajectory = evaluation.exact_match(faulty.calls, reference.calls)
    answer = evaluation.numeric_match(faulty.answer, reference.answer)
    assert trajectory * answer == 0


@pytest.mark.parametrize(
    ("actual", "exact", "in_order", "any_order", "precision", "recall"),
    [
        ([A, B], 1, 1, 1, 1, 1),
        ([A, C, B], 0, 1, 1, 2 / 3, 1),
        ([B, A], 0, 0, 1, 1, 1),
        ([A, A], 0, 0, 0, 1 / 2, 1 / 2),
        ([C], 0, 0, 0, 0, 0),
    ],
)
def test_trajectory_metrics(actual, exact, in_order, any_order, precision, recall):
    expected = [A, B]
    assert evaluation.exact_match(actual, expected) == exact
    assert evaluation.in_order_match(actual, expected) == in_order
    assert evaluation.any_order_match(actual, expected) == any_order
    assert evaluation.precision_recall(actual, expected) == pytest.approx((precision, recall))


@pytest.mark.parametrize(
    ("answer", "score"),
    [
        ("The mass is **11.3 g**.", 1),
        ("With a density of 2.70 g/cm³ the mass is 11.31 grams.", 1),
        ("The mass is 113.1 g.", 0),
        ("The density is 11.31 g/cm3.", 0),
        ("It is 11.31 kg.", 0),
        ("Done.", 0),
    ],
)
def test_numeric_match(answer, score):
    assert evaluation.numeric_match(answer, "The mass is 11.31 g.") == score


def test_wilson_interval_solves_the_score_equation():
    k, n, z = 34, 40, stats.norm.ppf(0.975)
    for p in stats.wilson_interval(k, n):
        assert abs(k / n - p) / math.sqrt(p * (1 - p) / n) == pytest.approx(z)
    assert stats.wilson_interval(0, 10)[0] == pytest.approx(0, abs=1e-12)


def test_sample_size_reaches_the_requested_power():
    rng = np.random.default_rng(0)
    total = stats.total_sample_size(0.9, 0.85, 0.1, two_sided=False)
    n_new = round(0.1 * total)
    old = rng.binomial(total - n_new, 0.9, 50_000)
    new = rng.binomial(n_new, 0.85, 50_000)
    z = stats.two_proportion_z(old, total - n_new, new, n_new)
    assert np.mean(z > stats.norm.ppf(0.95)) == pytest.approx(0.8, abs=0.02)
    assert stats.two_proportion_z(5, 5, 5, 5) == 0


def test_kappa_matches_scikit_learn():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 3, (2, 200))
    assert stats.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_position_bias_recovers_a_known_bias():
    rng = np.random.default_rng(2)
    prefers_a = rng.random(100_000) < 0.7
    ab = (rng.random(prefers_a.size) < 0.3) | prefers_a
    ba = (rng.random(prefers_a.size) < 0.3) | ~prefers_a
    estimate, error = stats.position_bias(ab, ba)
    assert estimate == pytest.approx(0.3, abs=4 * error)


class StubClient:
    """Stands in for `genai.Client`: returns fixed verdicts and records the requests."""

    def __init__(self, *winners: str):
        self.requests = []
        self._winners = iter(winners)
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config):
        assert isinstance(config, types.GenerateContentConfig)
        self.requests.append(contents)
        text = json.dumps({"reason": "stub", "winner": next(self._winners)})
        content = types.Content(role="model", parts=[types.Part(text=text)])
        return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


@pytest.mark.parametrize(
    ("in_ab", "in_ba", "winner"),
    [
        ("answer_1", "answer_2", "A"),
        ("answer_2", "answer_1", "B"),
        ("answer_1", "answer_1", "tie"),
        ("tie", "answer_1", "tie"),
    ],
)
def test_judge_needs_the_same_winner_in_both_orders(in_ab, in_ba, winner):
    client = StubClient(in_ab, in_ba)
    assert judge.judge_both_orders(client, "stub", "q", "ref", "AAA", "BBB") == winner
    first, second = client.requests
    assert first.index("AAA") < first.index("BBB")
    assert second.index("BBB") < second.index("AAA")


@pytest.mark.parametrize("behaviour", Behaviour)
def test_adk_evaluators_agree_with_this_package(behaviour):
    pytest.importorskip("rouge_score")
    from google.adk.evaluation.eval_case import IntermediateData, Invocation
    from google.adk.evaluation.eval_metrics import EvalMetric, ToolTrajectoryCriterion
    from google.adk.evaluation.final_response_match_v1 import RougeEvaluator
    from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator

    def invocation(record):
        return Invocation(
            user_content=types.UserContent(QUESTION),
            final_response=types.ModelContent(record.answer),
            intermediate_data=IntermediateData(
                tool_uses=[types.FunctionCall(name=c.name, args=dict(c.args)) for c in record.calls]
            ),
        )

    actual, expected = run(behaviour), run(Behaviour.CORRECT)
    pair = [invocation(actual)], [invocation(expected)]
    for match_type, function in {
        "EXACT": evaluation.exact_match,
        "IN_ORDER": evaluation.in_order_match,
        "ANY_ORDER": evaluation.any_order_match,
    }.items():
        metric = EvalMetric(
            metric_name="tool_trajectory_avg_score",
            criterion=ToolTrajectoryCriterion(threshold=1.0, match_type=match_type),
        )
        result = TrajectoryEvaluator(eval_metric=metric).evaluate_invocations(*pair)
        assert result.overall_score == function(actual.calls, expected.calls)
    rouge = RougeEvaluator(EvalMetric(metric_name="response_match_score", threshold=0.8))
    assert rouge.evaluate_invocations(*pair).overall_score == pytest.approx(
        evaluation.rouge1_f1(actual.answer, expected.answer)
    )


def test_adk_eval_set():
    pytest.importorskip("agentplatform", reason='needs "google-adk[eval]"')
    from google.adk.evaluation.agent_evaluator import AgentEvaluator

    def evaluate(behaviour):
        asyncio.run(
            AgentEvaluator.evaluate(
                scripted_agent(behaviour), str(EVAL_SET), num_runs=1, print_detailed_results=False
            )
        )

    evaluate(Behaviour.CORRECT)
    with pytest.raises(AssertionError, match="tool_trajectory_avg_score"):
        evaluate(Behaviour.EXTRA_STEP)
    with pytest.raises(AssertionError, match="numeric_match"):
        evaluate(Behaviour.WRONG_ANSWER)
