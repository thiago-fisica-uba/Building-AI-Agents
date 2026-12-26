"""An agent used as a tool: a specialist that writes example code.

`AgentTool` hides the specialist behind an ordinary tool declaration. The root agent
sends one request, receives the final text and keeps control of the conversation, which
is the difference from a sub-agent to which the conversation is transferred.
"""

from google.adk.agents import Agent
from google.adk.tools import AgentTool

MODEL_NAME = "gemini-3.8-flash"

CODE_EXPERT_INSTRUCTION = """
You write short, complete Python examples that show how to run a given language model.

The request states the exact model identifier. Use it verbatim. If it is missing, answer
that you need it instead of choosing one.

- Open-weight models on the Hugging Face Hub: use `transformers`, with
  `AutoTokenizer.apply_chat_template` and `AutoModelForCausalLM.from_pretrained(...,
  device_map="auto", dtype="auto")`, or the matching multimodal class if the input
  includes images. If the repository requires accepting a license, say so and mention
  `hf auth login`.
- Models served through an API: use the official client library, `google-genai` for Gemini
  and `anthropic` for Claude. If the request says that the model is retired, say that the
  call will fail and do not present the example as working.

Start with the `pip install` line. Read API keys from environment variables and never
write a key in the code. Comment only the lines that need an explanation. State that the
code has not been executed.
"""

code_expert_agent = Agent(
    model=MODEL_NAME,
    name="code_expert_agent",
    description=(
        "Writes a Python example that runs one language model. The request must contain "
        "the exact model identifier, whether it has open weights, and its availability."
    ),
    instruction=CODE_EXPERT_INSTRUCTION,
)

code_expert_tool = AgentTool(agent=code_expert_agent)
