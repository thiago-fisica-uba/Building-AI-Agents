# Laboratory assistant

A small multi-agent system in ADK that answers questions about the density, melting point and mass of metal samples, with
the code used in `../agent_evaluation.ipynb` to evaluate it.

```mermaid
flowchart LR
    user --> lab_coordinator
    lab_coordinator --> materials_agent
    materials_agent --> mechanics_agent
    materials_agent --- t1[get_density, get_melting_point]
    mechanics_agent --- t2[sphere_mass, cube_mass]
```

`lab_coordinator` transfers every question to `materials_agent`. For a mass, `materials_agent` looks up the density and
transfers to `mechanics_agent`, which computes the result. The tools are deterministic and cover aluminium, copper and iron.

| File | Content |
| --- | --- |
| `agent.py` | Tools, `build_agent` and `root_agent` with `gemini-3.8-flash` |
| `scripted_model.py` | Deterministic stand-in for the model, with known faults, used to test the evaluation code |
| `evaluation.py` | Trajectory and response metrics, and the custom ADK metric `numeric_match` |
| `stats.py` | Wilson interval, sample sizes, Cohen's kappa and position bias |
| `judge.py` | Pairwise judge with Gemini, in both presentation orders |
| `eval/` | ADK eval set and thresholds |

## How to run

The evaluation module of ADK requires `google-genai` below 3, so a separate virtual environment is used. From
`Class-5-Evaluation`:

```
pip install "google-adk[eval]==2.17.1" matplotlib scipy jupyterlab
adk web .
```

The model needs a key in `lab_assistant/.env`:

```
GOOGLE_API_KEY=...
```

The eval set is run with the agent and its thresholds by

```
PYTHONPATH=. adk eval lab_assistant lab_assistant/eval/lab_questions.test.json \
    --config_file_path lab_assistant/eval/test_config.json
```

The offline tests need `pytest` and `scikit-learn`, and are run from the root of the repository with
`pytest tests/test_evaluation.py`.

## Example queries

- What is the mass in grams of a solid aluminium sphere 2.0 cm in diameter?
- What is the mass of an iron cube with a side of 3 cm?
- What is the melting point of copper?
