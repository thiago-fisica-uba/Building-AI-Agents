"""Laboratory assistant built with ADK: a coordinator and two specialised sub-agents.

`materials_agent` looks up properties of metals and `mechanics_agent` computes masses.
The tools are deterministic, so every variation between two runs comes from the model.
"""

import math
from collections.abc import Mapping

from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm

MODEL = "gemini-3.8-flash"

# Rounded handbook values: density at room temperature in g/cm3, melting point in Celsius.
MATERIALS: dict[str, dict[str, float]] = {
    "aluminium": {"density_g_cm3": 2.70, "melting_point_c": 660.3},
    "copper": {"density_g_cm3": 8.96, "melting_point_c": 1084.6},
    "iron": {"density_g_cm3": 7.87, "melting_point_c": 1538},
}


def _lookup(material: str, key: str) -> dict:
    """Return one tabulated property of `material`, or an error message."""
    entry = MATERIALS.get(material.strip().lower())
    if entry is None:
        return {"error": f"Unknown material '{material}'. Available: {', '.join(MATERIALS)}."}
    return {key: entry[key]}


def get_density(material: str) -> dict:
    """Return the density of a metal in g/cm3.

    Args:
        material: Name of the metal in lower case: aluminium, copper or iron.
    """
    return _lookup(material, "density_g_cm3")


def get_melting_point(material: str) -> dict:
    """Return the melting point of a metal in degrees Celsius.

    Args:
        material: Name of the metal in lower case: aluminium, copper or iron.
    """
    return _lookup(material, "melting_point_c")


def _solid_mass(density_g_cm3: float, length_cm: float, shape_factor: float) -> dict:
    """Return the mass in grams of a solid of volume `shape_factor * length_cm**3`."""
    if density_g_cm3 <= 0 or length_cm <= 0:
        return {"error": "Density and length must be positive."}
    return {"mass_g": round(density_g_cm3 * shape_factor * length_cm**3, 4)}


def sphere_mass(density_g_cm3: float, diameter_cm: float) -> dict:
    """Return the mass in grams of a solid sphere.

    Args:
        density_g_cm3: Density of the material in g/cm3.
        diameter_cm: Diameter (not radius) of the sphere in cm.
    """
    return _solid_mass(density_g_cm3, diameter_cm, math.pi / 6)


def cube_mass(density_g_cm3: float, side_cm: float) -> dict:
    """Return the mass in grams of a solid cube.

    Args:
        density_g_cm3: Density of the material in g/cm3.
        side_cm: Side of the cube in cm.
    """
    return _solid_mass(density_g_cm3, side_cm, 1.0)


def build_agent(models: Mapping[str, str | BaseLlm]) -> LlmAgent:
    """Build the coordinator with its two sub-agents.

    Args:
        models: Model of each agent, under the keys "coordinator", "materials" and
            "mechanics". Each value is a model name or an ADK model object.
    """
    materials_agent = LlmAgent(
        name="materials_agent",
        model=models["materials"],
        description="Looks up the density and the melting point of a metal.",
        instruction=(
            "Look up only the material properties that the question needs, with your tools. "
            "If the user asks for a property, answer with its value and unit. "
            "If the user asks for a mass, look up the density and then transfer to "
            "mechanics_agent. Never state a value from memory."
        ),
        tools=[get_density, get_melting_point],
    )
    mechanics_agent = LlmAgent(
        name="mechanics_agent",
        model=models["mechanics"],
        description="Computes the mass of a sphere or a cube once the density is known.",
        instruction=(
            "Compute the mass with your tools, using the density found by materials_agent. "
            "Answer in one sentence of the form: 'The mass of the <material> <shape> "
            "<size> cm in <dimension> is <mass> g.' Give the mass in grams with two decimals."
        ),
        tools=[sphere_mass, cube_mass],
    )
    return LlmAgent(
        name="lab_coordinator",
        model=models["coordinator"],
        description="Routes laboratory questions to the right specialist.",
        instruction=(
            "Do not answer the question yourself. Any question about a metal needs its "
            "properties first, so transfer to materials_agent."
        ),
        sub_agents=[materials_agent, mechanics_agent],
    )


root_agent = build_agent({"coordinator": MODEL, "materials": MODEL, "mechanics": MODEL})
