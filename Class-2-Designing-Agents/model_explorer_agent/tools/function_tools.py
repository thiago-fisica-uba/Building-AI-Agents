"""Function tools: specifications of a few language models and a memory estimate.

ADK builds the declaration that the model sees from the signature and docstring of
each public function, so the docstrings below are part of the prompt. Every
function returns a dictionary whose "status" is "success" or "error".
"""

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

# Memory needed for inference relative to the weights alone. Rule of thumb from
# https://blog.eleuther.ai/transformer-math/ . It covers the forward pass of a short
# prompt; the key-value cache of a long context is not included.
INFERENCE_OVERHEAD = 1.2
SUPPORTED_PRECISIONS_BITS = (4, 8, 16, 32)
BYTES_PER_GB = 1e9
BYTES_PER_GIB = 2**30


@dataclass(frozen=True)
class Benchmark:
    """One published score, in percent, with the protocol under which it was measured."""

    name: str
    score_percent: float
    protocol: str
    source: str


@dataclass(frozen=True)
class ModelSpec:
    """Published specification of one model.

    parameters_billions is in units of 10^9 and is None when the developer does not
    disclose it. For open-weight models with a dense architecture it is the tensor count
    of the checkpoint, as reported by the Hugging Face Hub. A context window published
    as "128K" is stored as 128 * 1024 tokens.
    """

    alias: str
    model_id: str
    name: str
    developer: str
    open_weights: bool
    parameters_billions: float | None
    architecture: str
    context_window_tokens: int
    input_modalities: tuple[str, ...]
    license: str
    availability: str
    benchmarks: tuple[Benchmark, ...]
    sources: tuple[str, ...]


GEMMA_3_REPORT = "https://arxiv.org/abs/2503.19786"
GEMMA_2_REPORT = "https://arxiv.org/abs/2408.00118"
GEMMA_TERMS = "https://ai.google.dev/gemma/terms"
QWEN_CODER_REPORT = "https://arxiv.org/abs/2409.12186"
LLAMA_3_3_CARD = (
    "https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/MODEL_CARD.md"
)
LLAMA_3_1_CARD = (
    "https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md"
)
DEEPSEEK_R1_CARD = "https://github.com/deepseek-ai/DeepSeek-R1"
CLAUDE_3_7_POST = "https://www.anthropic.com/news/claude-3-7-sonnet"

WEIGHTS_ON_HUB = "Weights on the Hugging Face Hub"
WEIGHTS_ON_HUB_GATED = "Weights on the Hugging Face Hub after accepting the license"

MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        alias="gemma-3-27b",
        model_id="google/gemma-3-27b-it",
        name="Gemma 3 27B Instruct",
        developer="Google DeepMind",
        open_weights=True,
        parameters_billions=27.43,
        architecture="Dense transformer with a vision encoder",
        context_window_tokens=131_072,
        input_modalities=("text", "image"),
        license="Gemma Terms of Use",
        availability=WEIGHTS_ON_HUB_GATED,
        benchmarks=(
            Benchmark("MMLU", 76.9, "0-shot", GEMMA_3_REPORT),
            Benchmark("MMLU-Pro", 67.5, "0-shot", GEMMA_3_REPORT),
            Benchmark("HumanEval", 87.8, "0-shot, pass@1", GEMMA_3_REPORT),
        ),
        sources=(
            GEMMA_3_REPORT,
            "https://huggingface.co/api/models/google/gemma-3-27b-it",
            GEMMA_TERMS,
        ),
    ),
    ModelSpec(
        alias="gemma-2-9b",
        model_id="google/gemma-2-9b-it",
        name="Gemma 2 9B Instruct",
        developer="Google DeepMind",
        open_weights=True,
        parameters_billions=9.24,
        architecture="Dense transformer",
        context_window_tokens=8_192,
        input_modalities=("text",),
        license="Gemma Terms of Use",
        availability=WEIGHTS_ON_HUB_GATED,
        benchmarks=(
            Benchmark("MMLU", 72.3, "few-shot", GEMMA_2_REPORT),
            Benchmark(
                "HumanEval", 40.2, "pass@1, pre-trained checkpoint", GEMMA_2_REPORT
            ),
        ),
        sources=(
            GEMMA_2_REPORT,
            "https://huggingface.co/api/models/google/gemma-2-9b-it",
            GEMMA_TERMS,
        ),
    ),
    ModelSpec(
        alias="llama-3.3-70b",
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        name="Llama 3.3 70B Instruct",
        developer="Meta",
        open_weights=True,
        parameters_billions=70.55,
        architecture="Dense transformer",
        context_window_tokens=131_072,
        input_modalities=("text",),
        license="Llama 3.3 Community License",
        availability=WEIGHTS_ON_HUB_GATED,
        benchmarks=(
            Benchmark("MMLU", 86.0, "0-shot, chain of thought", LLAMA_3_3_CARD),
            Benchmark("MMLU-Pro", 68.9, "5-shot, chain of thought", LLAMA_3_3_CARD),
            Benchmark("HumanEval", 88.4, "0-shot, pass@1", LLAMA_3_3_CARD),
        ),
        sources=(
            LLAMA_3_3_CARD,
            "https://huggingface.co/api/models/meta-llama/Llama-3.3-70B-Instruct",
        ),
    ),
    ModelSpec(
        alias="llama-3.1-8b",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        name="Llama 3.1 8B Instruct",
        developer="Meta",
        open_weights=True,
        parameters_billions=8.03,
        architecture="Dense transformer",
        context_window_tokens=131_072,
        input_modalities=("text",),
        license="Llama 3.1 Community License",
        availability=WEIGHTS_ON_HUB_GATED,
        benchmarks=(
            Benchmark("MMLU", 73.0, "0-shot, chain of thought", LLAMA_3_1_CARD),
            Benchmark("MMLU-Pro", 48.3, "5-shot, chain of thought", LLAMA_3_1_CARD),
            Benchmark("HumanEval", 72.6, "0-shot, pass@1", LLAMA_3_1_CARD),
        ),
        sources=(
            LLAMA_3_1_CARD,
            "https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct",
        ),
    ),
    ModelSpec(
        alias="deepseek-r1",
        model_id="deepseek-ai/DeepSeek-R1",
        name="DeepSeek R1",
        developer="DeepSeek",
        open_weights=True,
        parameters_billions=671.0,
        architecture="Mixture of experts, 37 billion parameters active per token",
        context_window_tokens=131_072,
        input_modalities=("text",),
        license="MIT",
        availability=WEIGHTS_ON_HUB,
        benchmarks=(
            Benchmark("MMLU", 90.8, "pass@1", DEEPSEEK_R1_CARD),
            Benchmark("MMLU-Pro", 84.0, "exact match", DEEPSEEK_R1_CARD),
            Benchmark("MATH-500", 97.3, "pass@1", DEEPSEEK_R1_CARD),
        ),
        sources=(DEEPSEEK_R1_CARD,),
    ),
    ModelSpec(
        alias="qwen2.5-coder-32b",
        model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
        name="Qwen2.5 Coder 32B Instruct",
        developer="Alibaba Qwen",
        open_weights=True,
        parameters_billions=32.76,
        architecture="Dense transformer",
        context_window_tokens=131_072,
        input_modalities=("text",),
        license="Apache 2.0",
        availability=WEIGHTS_ON_HUB,
        benchmarks=(
            Benchmark("HumanEval", 92.7, "pass@1", QWEN_CODER_REPORT),
            Benchmark("MBPP", 90.2, "pass@1", QWEN_CODER_REPORT),
        ),
        sources=(
            QWEN_CODER_REPORT,
            "https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct",
            "https://huggingface.co/api/models/Qwen/Qwen2.5-Coder-32B-Instruct",
        ),
    ),
    ModelSpec(
        alias="gemini-3.8-flash",
        model_id="gemini-3.8-flash",
        name="Gemini 3.8 Flash",
        developer="Google DeepMind",
        open_weights=False,
        parameters_billions=None,
        architecture="Not disclosed",
        context_window_tokens=1_048_576,
        input_modalities=("text", "image", "video", "audio", "PDF"),
        license="Proprietary, served through an API",
        availability="Stable in the Gemini API (November 2026)",
        benchmarks=(),
        sources=("https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash",),
    ),
    ModelSpec(
        alias="gemini-2.5-flash",
        model_id="gemini-2.5-flash",
        name="Gemini 2.5 Flash",
        developer="Google DeepMind",
        open_weights=False,
        parameters_billions=None,
        architecture="Not disclosed",
        context_window_tokens=1_048_576,
        input_modalities=("text", "image", "video", "audio"),
        license="Proprietary, served through an API",
        availability="Gemini API, only for accounts that already used it (November 2026)",
        benchmarks=(),
        sources=("https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash",),
    ),
    ModelSpec(
        alias="claude-3.7-sonnet",
        model_id="claude-3-7-sonnet-20250219",
        name="Claude 3.7 Sonnet",
        developer="Anthropic",
        open_weights=False,
        parameters_billions=None,
        architecture="Not disclosed",
        context_window_tokens=200_000,
        input_modalities=("text", "image"),
        license="Proprietary, served through an API",
        availability="Retired from the Claude API on 19 February 2026",
        benchmarks=(
            Benchmark(
                "SWE-bench Verified",
                63.7,
                "subset of 489 tasks, without scaffold",
                CLAUDE_3_7_POST,
            ),
            Benchmark(
                "SWE-bench Verified",
                70.3,
                "subset of 489 tasks, high-compute scaffold",
                CLAUDE_3_7_POST,
            ),
        ),
        sources=(
            CLAUDE_3_7_POST,
            "https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/sonnet-3-7",
            "https://platform.claude.com/docs/en/about-claude/model-deprecations",
        ),
    ),
)


def _normalize(name: str) -> str:
    """Keep only lower-case letters and digits, so that spelling variants coincide."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _accepted_names(spec: ModelSpec) -> set[str]:
    """Normalized names that identify a model unambiguously."""
    repository_name = spec.model_id.split("/")[-1]
    return {
        _normalize(name)
        for name in (spec.alias, spec.name, spec.model_id, repository_name)
    }


def _find_spec(model_name: str) -> ModelSpec | None:
    """Return the model whose alias, name or identifier equals the given name."""
    query = _normalize(model_name)
    for spec in MODEL_SPECS:
        if query in _accepted_names(spec):
            return spec
    return None


def _lookup_error(model_name: str) -> dict[str, Any]:
    """Error result for an unknown name, with the aliases that contain it, if any."""
    query = _normalize(model_name)
    candidates = [
        spec.alias
        for spec in MODEL_SPECS
        if query and any(query in name for name in _accepted_names(spec))
    ]
    return {
        "status": "error",
        "error_message": f"No model in the table is called '{model_name}'.",
        "candidates": candidates,
        "available_models": [spec.alias for spec in MODEL_SPECS],
    }


def _memory(parameters_billions: float, precision_bits: int) -> dict[str, float]:
    """Memory of the weights and memory suggested for inference."""
    weight_bytes = parameters_billions * 1e9 * precision_bits / 8
    inference_bytes = INFERENCE_OVERHEAD * weight_bytes
    return {
        "weights_gb": round(weight_bytes / BYTES_PER_GB, 2),
        "inference_gb": round(inference_bytes / BYTES_PER_GB, 2),
        "inference_gib": round(inference_bytes / BYTES_PER_GIB, 2),
    }


def _describe(spec: ModelSpec) -> dict[str, Any]:
    """Specification as a dictionary, with memory estimates for open-weight models."""
    description = asdict(spec)
    if spec.parameters_billions is not None:
        description["memory_estimates"] = {
            f"{bits}-bit": _memory(spec.parameters_billions, bits) for bits in (16, 8, 4)
        }
    return description


def get_model_specs(model_name: str) -> dict[str, Any]:
    """Look up the published specification of one language model.

    Args:
        model_name: Alias, full name or identifier, for example 'gemma-3-27b',
            'Llama 3.3 70B Instruct' or 'deepseek-ai/DeepSeek-R1'. A family name such as
            'gemma' is not enough: the result is then an error that lists the candidates.

    Returns:
        On success, "model" holds the parameter count, context window, license,
        availability, benchmark scores with their protocol, estimated memory and source
        URLs. On error, "candidates" and "available_models" list valid aliases.
    """
    spec = _find_spec(model_name)
    if spec is None:
        return _lookup_error(model_name)
    return {"status": "success", "model": _describe(spec)}


def compare_models(first_model: str, second_model: str) -> dict[str, Any]:
    """Compare two different language models of the table.

    Args:
        first_model: Alias, full name or identifier of the first model.
        second_model: Alias, full name or identifier of the second model.

    Returns:
        On success, both specifications, the ratios first/second of parameters and
        context window, and the benchmarks reported for both models. Scores obtained with
        different protocols are not directly comparable. If either name is unknown the
        result is an error with one entry per unknown name.
    """
    first, second = _find_spec(first_model), _find_spec(second_model)
    failures = [
        _lookup_error(name)
        for name, spec in ((first_model, first), (second_model, second))
        if spec is None
    ]
    if first is None or second is None:
        return {
            "status": "error",
            "error_message": "The comparison needs two models of the table.",
            "failed_lookups": failures,
        }
    if first is second:
        return {
            "status": "error",
            "error_message": f"Both names refer to the same model, {first.alias}.",
        }

    parameter_ratio = None
    if first.parameters_billions is not None and second.parameters_billions is not None:
        parameter_ratio = round(first.parameters_billions / second.parameters_billions, 3)

    shared_benchmarks = [
        {
            "benchmark": a.name,
            "first": {"score_percent": a.score_percent, "protocol": a.protocol},
            "second": {"score_percent": b.score_percent, "protocol": b.protocol},
            "same_protocol": a.protocol == b.protocol,
        }
        for a in first.benchmarks
        for b in second.benchmarks
        if a.name == b.name
    ]
    return {
        "status": "success",
        "first": _describe(first),
        "second": _describe(second),
        "parameter_ratio": parameter_ratio,
        "context_window_ratio": round(
            first.context_window_tokens / second.context_window_tokens, 3
        ),
        "shared_benchmarks": shared_benchmarks,
    }


def estimate_vram(parameters_billions: float, precision_bits: int = 16) -> dict[str, Any]:
    """Estimate the GPU memory needed to run a model locally.

    The weights take parameters * bits / 8 bytes, and inference is estimated as 1.2
    times that amount. The key-value cache of a long context comes on top.

    Args:
        parameters_billions: Number of parameters in units of 10^9, for example 8 or 70.
        precision_bits: Bits per weight: 32, 16 (FP16 or BF16), 8 or 4.

    Returns:
        On success, the memory of the weights in GB (10^9 bytes) and the memory suggested
        for inference in GB and GiB (2^30 bytes). GPU capacities are given in GiB.
    """
    if not math.isfinite(parameters_billions) or parameters_billions <= 0:
        return {
            "status": "error",
            "error_message": "parameters_billions must be a positive, finite number.",
        }
    if precision_bits not in SUPPORTED_PRECISIONS_BITS:
        return {
            "status": "error",
            "error_message": f"precision_bits must be one of {SUPPORTED_PRECISIONS_BITS}.",
        }
    return {
        "status": "success",
        "parameters_billions": parameters_billions,
        "precision_bits": precision_bits,
        **_memory(parameters_billions, precision_bits),
        "note": "The key-value cache of a long context is not included.",
    }
