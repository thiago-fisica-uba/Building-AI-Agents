"""Run an ADK agent and compare the run with a reference: trajectory and response metrics."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from google.adk.agents import BaseAgent
from google.adk.evaluation.eval_case import ConversationScenario, Invocation
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.evaluator import EvalStatus, EvaluationResult, PerInvocationResult
from google.adk.runners import InMemoryRunner
from google.genai import types

NUMERIC_TOLERANCE = 0.01  # Largest relative error accepted in a numerical answer.


@dataclass(frozen=True)
class ToolCall:
    """One tool call: the tool's name and its arguments, sorted by name."""

    name: str
    args: tuple[tuple[str, object], ...] = ()

    @classmethod
    def of(cls, name: str, **args: object) -> "ToolCall":
        return cls(name, tuple(sorted(args.items())))

    def __str__(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.args)})"


@dataclass(frozen=True)
class RunRecord:
    """What the evaluation needs from one run: the tool calls in order and the answer."""

    calls: tuple[ToolCall, ...]
    answer: str


async def run_agent(agent: BaseAgent, question: str) -> RunRecord:
    """Ask `question` in a new session and record the tool calls and the final answer."""
    runner = InMemoryRunner(agent=agent, app_name="lab_assistant_evaluation")
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id="evaluator"
    )
    message = types.Content(role="user", parts=[types.Part(text=question)])
    calls: list[ToolCall] = []
    answer = ""
    async for event in runner.run_async(
        user_id="evaluator", session_id=session.id, new_message=message
    ):
        calls += [ToolCall.of(c.name, **(c.args or {})) for c in event.get_function_calls()]
        if event.is_final_response() and event.content and event.content.parts:
            answer = "".join(part.text or "" for part in event.content.parts)
    return RunRecord(tuple(calls), answer)


def exact_match(actual: Sequence[ToolCall], expected: Sequence[ToolCall]) -> float:
    """Return 1.0 if both trajectories have the same calls in the same order."""
    return float(tuple(actual) == tuple(expected))


def in_order_match(actual: Sequence[ToolCall], expected: Sequence[ToolCall]) -> float:
    """Return 1.0 if `expected` is a subsequence of `actual`; extra calls are allowed."""
    remaining = iter(actual)
    return float(all(call in remaining for call in expected))


def any_order_match(actual: Sequence[ToolCall], expected: Sequence[ToolCall]) -> float:
    """Return 1.0 if `actual` contains every expected call, whatever the order."""
    return float(not Counter(expected) - Counter(actual))


def precision_recall(
    actual: Sequence[ToolCall], expected: Sequence[ToolCall]
) -> tuple[float, float]:
    """Return the fraction of calls that were expected and of expected calls that were made."""
    if not actual or not expected:
        raise ValueError("Precision and recall need two non-empty trajectories.")
    hits = (Counter(actual) & Counter(expected)).total()
    return hits / len(actual), hits / len(expected)


def rouge1_f1(answer: str, reference: str) -> float:
    """Return the ROUGE-1 F1 score: unigram overlap, in lower case and without stemming."""
    tokens_a, tokens_r = (
        Counter(re.findall(r"[a-z0-9]+", text.lower())) for text in (answer, reference)
    )
    hits = (tokens_a & tokens_r).total()
    return 2 * hits / (tokens_a.total() + tokens_r.total()) if hits else 0.0


def _last_quantity(text: str) -> tuple[float, str] | None:
    """Return the last quantity given in g or g/cm3, as (value, unit); None if absent."""
    plain = text.replace("*", "").replace("cm³", "cm3").replace("cm^3", "cm3")
    found = re.findall(r"(\d+(?:\.\d+)?)\s*(g/cm3|g|grams)(?![\w/])", plain)
    if not found:
        return None
    value, unit = found[-1]
    return float(value), "g" if unit == "grams" else unit


def numeric_match(answer: str, reference: str) -> float:
    """Return 1.0 if the quantity in `answer` is within 1% of the one in `reference`."""
    expected = _last_quantity(reference)
    if expected is None:
        raise ValueError(f"The reference has no quantity in g or g/cm3: {reference!r}")
    given = _last_quantity(answer)
    if given is None or given[1] != expected[1]:
        return 0.0
    return float(abs(given[0] - expected[0]) <= NUMERIC_TOLERANCE * expected[0])


def numeric_match_metric(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """Expose `numeric_match` to ADK as a custom metric (see eval/test_config.json)."""
    if not expected_invocations:
        raise ValueError("numeric_match needs reference answers.")
    if eval_metric.criterion is None:
        raise ValueError("numeric_match needs a threshold in the evaluation config.")
    threshold = eval_metric.criterion.threshold

    def status(score: float) -> EvalStatus:
        return EvalStatus.PASSED if score >= threshold else EvalStatus.FAILED

    results = []
    for actual, expected in zip(actual_invocations, expected_invocations, strict=True):
        score = numeric_match(_text(actual.final_response), _text(expected.final_response))
        results.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=expected,
                score=score,
                eval_status=status(score),
            )
        )
    overall = sum(result.score for result in results) / len(results)
    return EvaluationResult(
        overall_score=overall,
        overall_eval_status=status(overall),
        per_invocation_results=results,
    )


def _text(content: types.Content | None) -> str:
    return "".join(part.text or "" for part in (content.parts or [])) if content else ""
