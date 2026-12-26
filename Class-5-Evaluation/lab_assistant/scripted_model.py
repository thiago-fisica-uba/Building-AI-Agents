"""Deterministic stand-in for the language model, used to test the evaluation code.

`ScriptedModel` is not a language model. Each agent receives a fixed list of steps that
depends on a chosen `Behaviour`, so the correct behaviour and every fault are known in
advance and the verdict of a metric can be compared with the truth.
"""

import re
from collections.abc import AsyncGenerator
from enum import StrEnum
from typing import Literal

from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types

from .agent import MATERIALS, build_agent

Role = Literal["coordinator", "materials", "mechanics"]


class Behaviour(StrEnum):
    """What the scripted system does with a question about the mass of a sphere."""

    CORRECT = "correct"
    PARAPHRASE = "paraphrase"  # correct, with an answer worded differently
    WRONG_TOOL = "wrong tool"  # computes a cube instead of a sphere
    WRONG_ARGUMENT = "wrong argument"  # passes the radius as the diameter
    EXTRA_STEP = "extra step"  # also looks up the melting point
    LATE_LOOKUP = "late lookup"  # computes first, checks the density afterwards
    WRONG_ANSWER = "wrong answer"  # right calls, decimal point misplaced in the answer
    NO_ANSWER = "no answer"  # right calls, the value is never reported


FAULTS = tuple(b for b in Behaviour if b not in (Behaviour.CORRECT, Behaviour.PARAPHRASE))

_QUESTION = re.compile(rf"\b({'|'.join(MATERIALS)})\b(?: sphere ([\d.]+) cm)?")


def _call(name: str, **args: object) -> types.Part:
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def _transfer(agent_name: str) -> types.Part:
    return _call("transfer_to_agent", agent_name=agent_name)


class ScriptedModel(BaseLlm):
    """Plays the next step of a fixed script for one agent of the laboratory assistant."""

    model: str = "scripted-stand-in"
    role: Role
    behaviour: Behaviour = Behaviour.CORRECT

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """Yield the step that follows the tool results this agent already has."""
        parts = [part for content in llm_request.contents for part in content.parts or []]
        # ADK shows an agent its own tool results as function responses, and those of the
        # other agents as quoted text, so counting responses gives the position in the script.
        step = sum(part.function_response is not None for part in parts)
        yield LlmResponse(
            content=types.Content(role="model", parts=[self._script(parts)[step]])
        )

    def _script(self, parts: list[types.Part]) -> list[types.Part]:
        """Return all the steps of this agent for the question found in `parts`."""
        question = next((m for p in parts if p.text and (m := _QUESTION.search(p.text))), None)
        if question is None:
            raise ValueError("The scripted model only knows questions on tabulated metals.")
        material, size = question.groups()
        late = self.behaviour is Behaviour.LATE_LOOKUP and size is not None

        if self.role == "coordinator":
            return [_transfer("mechanics_agent" if late else "materials_agent")]

        if self.role == "materials":
            script = [_call("get_density", material=material)]
            if self.behaviour is Behaviour.EXTRA_STEP:
                script.insert(0, _call("get_melting_point", material=material))
            if size is None:
                density = _find_result(parts, "density_g_cm3")
                text = f"The density of {material} is {density} g/cm3."
                return [*script, types.Part(text=text)]
            if late:
                return [*script, self._mass_answer(parts, material, size)]
            return [*script, _transfer("mechanics_agent")]

        density = _find_result(parts, "density_g_cm3") or MATERIALS[material]["density_g_cm3"]
        if self.behaviour is Behaviour.WRONG_TOOL:
            compute = _call("cube_mass", density_g_cm3=density, side_cm=float(size))
        else:
            wrong = self.behaviour is Behaviour.WRONG_ARGUMENT
            diameter = float(size) / 2 if wrong else float(size)
            compute = _call("sphere_mass", density_g_cm3=density, diameter_cm=diameter)
        if late:
            return [compute, _transfer("materials_agent")]
        return [compute, self._mass_answer(parts, material, size)]

    def _mass_answer(self, parts: list[types.Part], material: str, size: str) -> types.Part:
        """Return the final answer, built from the mass that the tool returned."""
        mass = _find_result(parts, "mass_g")
        if mass is None:  # The tool has not run yet; this step is not played.
            return types.Part(text="")
        if self.behaviour is Behaviour.NO_ANSWER:
            return types.Part(text="The density was found and the calculation is complete.")
        if self.behaviour is Behaviour.PARAPHRASE:
            return types.Part(text=f"It weighs about {mass:.1f} g, assuming solid {material}.")
        if self.behaviour is Behaviour.WRONG_ANSWER:
            mass *= 10
        return types.Part(
            text=f"The mass of the {material} sphere {size} cm in diameter is {mass:.2f} g."
        )


def _find_result(parts: list[types.Part], key: str) -> float | None:
    """Return the last value of `key` among the tool results visible to the agent."""
    value = None
    for part in parts:
        if part.function_response and key in (part.function_response.response or {}):
            value = float(part.function_response.response[key])
        elif part.text and (match := re.search(rf"'{key}': ([\d.]+)", part.text)):
            value = float(match.group(1))
    return value


def scripted_agent(behaviour: Behaviour = Behaviour.CORRECT) -> LlmAgent:
    """Build the laboratory assistant with scripted models that follow `behaviour`."""
    roles: tuple[Role, ...] = ("coordinator", "materials", "mechanics")
    return build_agent({role: ScriptedModel(role=role, behaviour=behaviour) for role in roles})
