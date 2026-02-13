"""Prompt Evaluation Framework using OpenRouter.

This script compares multiple prompting strategies on a shared dataset of
math word problems and computes quantitative metrics for each strategy.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv


# -------------------------------
# Configuration constants
# -------------------------------
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# Free models prioritized for math reasoning/word problems (no Ollama router)
# Order: best reasoning depth first, then lighter fallbacks to stay within free tier limits
FREE_MODELS = [
    "stepfun/step-3.5-flash:free",  # Sparse MoE tuned for fast multi-step reasoning
    "deepseek/deepseek-r1-0528:free",  # Think-token rich model for complex math
    "qwen/qwen3-235b-a22b-thinking-2507",  # High-context reasoning-focused MoE
    "microsoft/phi-4-reasoning:free",  # 14B dense model optimized for math/science
]
DEFAULT_TIMEOUT_SECONDS = 60
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 2


@dataclass
class Usage:
    """Token usage information returned by the model provider."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class RunResult:
    """Single evaluation run for one question and one prompt strategy."""

    question: str
    expected_answer: str
    llm_response: str
    parsed_answer: Optional[str]
    is_correct: bool
    usage: Usage
    model_used: str = ""
    error: Optional[str] = None


def configure_logging() -> None:
    """Configure application-wide logging format and default level."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def load_api_key() -> str:
    """Load and validate OpenRouter API key from environment variables.

    Returns:
        str: API key value.

    Raises:
        ValueError: If OPENROUTER_API_KEY is missing or still set to placeholder.
    """
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing. Add it to your .env file.")

    if api_key == "your_key_here":
        raise ValueError(
            "OPENROUTER_API_KEY is still set to placeholder. Replace it with a real key."
        )

    return api_key


def load_dataset(dataset_path: str) -> List[Dict[str, str]]:
    """Load and validate the evaluation dataset from JSON.

    Args:
        dataset_path: File path for dataset JSON.

    Returns:
        List of dataset items with question and answer fields.

    Raises:
        FileNotFoundError: If dataset file does not exist.
        ValueError: If dataset format is invalid.
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must be a non-empty JSON array.")

    for index, item in enumerate(dataset, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset item #{index} must be a JSON object.")
        if "question" not in item or "answer" not in item:
            raise ValueError(f"Dataset item #{index} must include 'question' and 'answer'.")

    return dataset


def load_prompt_templates(prompts_dir: str) -> Dict[str, str]:
    """Load all required prompt templates from disk.

    Args:
        prompts_dir: Directory containing prompt text files.

    Returns:
        Mapping of strategy names to prompt template text.

    Raises:
        FileNotFoundError: If any required prompt file is missing.
    """
    prompt_files = {
        "zero_shot": "zero_shot.txt",
        "few_shot": "few_shot.txt",
        "few_shot_cot": "few_shot_cot.txt",
    }

    templates: Dict[str, str] = {}
    for strategy_name, file_name in prompt_files.items():
        path = os.path.join(prompts_dir, file_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Prompt file not found: {path}")
        with open(path, "r", encoding="utf-8") as prompt_file:
            templates[strategy_name] = prompt_file.read()

    return templates


def call_openrouter(api_key: str, prompt_text: str, model: str) -> Tuple[str, Usage, Dict[str, Any]]:
    """Send one prompt to OpenRouter and return model response and token usage.

    Args:
        api_key: OpenRouter API key.
        prompt_text: Fully formatted prompt.
        model: Model ID to use.

    Returns:
        Tuple containing model response text, usage dataclass, and raw response JSON.

    Raises:
        RuntimeError: If API call fails after retries.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Optional OpenRouter headers for telemetry/discoverability.
        "HTTP-Referer": "https://localhost",
        "X-Title": "Prompt Evaluation Framework",
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0,
    }

    last_error = "Unknown API error"

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=DEFAULT_TIMEOUT_SECONDS,
            )

            if response.status_code >= 400:
                last_error = f"HTTP {response.status_code}: {response.text}"
                logging.warning(
                    "OpenRouter request failed (attempt %s/%s): %s",
                    attempt + 1,
                    MAX_RETRIES + 1,
                    last_error,
                )
            else:
                response_json = response.json()
                message_content = (
                    response_json.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                usage_payload = response_json.get("usage", {})
                usage = Usage(
                    input_tokens=int(usage_payload.get("prompt_tokens", 0) or 0),
                    output_tokens=int(usage_payload.get("completion_tokens", 0) or 0),
                    total_tokens=int(usage_payload.get("total_tokens", 0) or 0),
                )
                return message_content, usage, response_json

        except requests.RequestException as request_error:
            last_error = str(request_error)
            logging.warning(
                "Network error (attempt %s/%s): %s",
                attempt + 1,
                MAX_RETRIES + 1,
                last_error,
            )

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))

    raise RuntimeError(f"OpenRouter API call failed after retries. Last error: {last_error}")


def extract_numeric_answer(text: str) -> Optional[str]:
    """Extract the most likely numeric answer from model text output.

    Strategy:
    1) Prefer values after labels like 'Final Answer:' or 'Answer:'.
    2) Otherwise, use the last numeric value in the entire response.

    Args:
        text: Raw model output.

    Returns:
        Numeric answer as a normalized string, or None if no number is found.
    """
    labeled_match = re.search(
        r"(?:final\s*answer|answer)\s*[:\-]?\s*([-+]?\d*\.?\d+)",
        text,
        flags=re.IGNORECASE,
    )
    if labeled_match:
        return normalize_number_string(labeled_match.group(1))

    all_numbers = re.findall(r"[-+]?\d*\.?\d+", text)
    if not all_numbers:
        return None

    return normalize_number_string(all_numbers[-1])


def normalize_number_string(value: str) -> str:
    """Normalize numeric strings so equivalent values compare reliably.

    Examples:
        '12.0' -> '12'
        '03.500' -> '3.5'

    Args:
        value: Candidate numeric string.

    Returns:
        Canonical numeric string representation.
    """
    numeric_value = float(value)
    if numeric_value.is_integer():
        return str(int(numeric_value))
    return f"{numeric_value:.10f}".rstrip("0").rstrip(".")


def is_answer_correct(expected: str, model_response: str) -> Tuple[bool, Optional[str]]:
    """Determine whether model output matches expected numeric answer.

    Args:
        expected: Ground-truth answer from dataset.
        model_response: Raw model output.

    Returns:
        Tuple of (is_correct flag, parsed model answer).
    """
    expected_normalized = normalize_number_string(expected)
    parsed_answer = extract_numeric_answer(model_response)

    if parsed_answer is None:
        return False, None

    return parsed_answer == expected_normalized, parsed_answer


def test_prompt_strategy(
    strategy_name: str,
    prompt_template: str,
    dataset: List[Dict[str, str]],
    api_key: str,
) -> List[RunResult]:
    """Evaluate one prompt strategy across all dataset examples.

    Args:
        strategy_name: Name of prompt strategy (e.g., zero_shot).
        prompt_template: Template containing {question} placeholder.
        dataset: List of evaluation questions and expected answers.
        api_key: OpenRouter API key.

    Returns:
        List of RunResult objects for this strategy.
    """
    run_results: List[RunResult] = []
    total_questions = len(dataset)

    for index, item in enumerate(dataset, start=1):
        question = item["question"]
        expected = str(item["answer"])
        prompt = prompt_template.format(question=question)

        # Progress indicator for visibility during long runs.
        print(f"[{strategy_name}] {index}/{total_questions} -> Running evaluation...", flush=True)

        success = False
        for model in FREE_MODELS:
            try:
                llm_response, usage, _ = call_openrouter(api_key=api_key, prompt_text=prompt, model=model)
                correct, parsed_answer = is_answer_correct(expected, llm_response)
                run_results.append(
                    RunResult(
                        question=question,
                        expected_answer=expected,
                        llm_response=llm_response,
                        parsed_answer=parsed_answer,
                        is_correct=correct,
                        usage=usage,
                        model_used=model,
                    )
                )
                success = True
                break
            except Exception as error:
                logging.warning(
                    "Model '%s' failed for strategy '%s' on question %s: %s",
                    model, strategy_name, index, error
                )
                continue

        if not success:
            logging.error(
                "All models failed for strategy '%s' on question %s", strategy_name, index
            )
            run_results.append(
                RunResult(
                    question=question,
                    expected_answer=expected,
                    llm_response="",
                    parsed_answer=None,
                    is_correct=False,
                    usage=Usage(),
                    model_used="",
                    error="All models failed",
                )
            )

    return run_results


def calculate_metrics(results_by_strategy: Dict[str, List[RunResult]]) -> Dict[str, Dict[str, float]]:
    """Compute aggregate metrics per prompt strategy.

    Args:
        results_by_strategy: Mapping of strategy to list of run results.

    Returns:
        Metrics dictionary keyed by strategy.
    """
    metrics: Dict[str, Dict[str, float]] = {}

    for strategy_name, runs in results_by_strategy.items():
        total_runs = len(runs)
        correct_runs = sum(1 for run in runs if run.is_correct)
        total_tokens = sum(run.usage.total_tokens for run in runs)
        avg_tokens = (total_tokens / total_runs) if total_runs else 0.0
        accuracy = (correct_runs / total_runs) if total_runs else 0.0
        efficiency = (accuracy / avg_tokens) if avg_tokens else 0.0

        metrics[strategy_name] = {
            "accuracy": round(accuracy, 4),
            "average_tokens": round(avg_tokens, 2),
            "efficiency_score": round(efficiency, 6),
            "correct_count": correct_runs,
            "total_count": total_runs,
        }

    return metrics


def save_results(
    output_path: str,
    results_by_strategy: Dict[str, List[RunResult]],
    metrics: Dict[str, Dict[str, float]],
) -> None:
    """Persist full evaluation details and summary metrics to JSON file.

    Args:
        output_path: Destination JSON file path.
        results_by_strategy: Per-strategy run results.
        metrics: Per-strategy aggregate metrics.
    """
    serialized_runs: Dict[str, List[Dict[str, Any]]] = {}

    for strategy_name, runs in results_by_strategy.items():
        serialized_runs[strategy_name] = [
            {
                "question": run.question,
                "expected_answer": run.expected_answer,
                "llm_response": run.llm_response,
                "parsed_answer": run.parsed_answer,
                "is_correct": run.is_correct,
                "error": run.error,
                "tokens": {
                    "input": run.usage.input_tokens,
                    "output": run.usage.output_tokens,
                    "total": run.usage.total_tokens,
                },
            }
            for run in runs
        ]

    payload = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "provider": "OpenRouter",
            "endpoint": OPENROUTER_URL,
            "free_models": FREE_MODELS,
        },
        "metrics": metrics,
        "results": serialized_runs,
    }

    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)


def print_summary_table(metrics: Dict[str, Dict[str, float]]) -> None:
    """Print a readable summary table for core evaluation metrics.

    Args:
        metrics: Calculated metrics by strategy.
    """
    print("\n=== Prompt Evaluation Summary ===")
    print(
        f"{'Strategy':<15} {'Accuracy':<10} {'Avg Tokens':<12} {'Efficiency':<12} {'Correct/Total':<12}"
    )
    print("-" * 66)

    for strategy_name, strategy_metrics in metrics.items():
        accuracy_pct = f"{strategy_metrics['accuracy'] * 100:.2f}%"
        avg_tokens = f"{strategy_metrics['average_tokens']:.2f}"
        efficiency = f"{strategy_metrics['efficiency_score']:.6f}"
        correct_total = (
            f"{int(strategy_metrics['correct_count'])}/{int(strategy_metrics['total_count'])}"
        )
        print(
            f"{strategy_name:<15} {accuracy_pct:<10} {avg_tokens:<12} {efficiency:<12} {correct_total:<12}"
        )


def main() -> None:
    """Orchestrate the end-to-end prompt evaluation workflow."""
    configure_logging()

    project_root = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(project_root, "dataset.json")
    prompts_dir = os.path.join(project_root, "prompts")
    output_path = os.path.join(project_root, "results.json")

    try:
        api_key = load_api_key()
        dataset = load_dataset(dataset_path)
        prompt_templates = load_prompt_templates(prompts_dir)

        logging.info("Loaded %s dataset items.", len(dataset))
        logging.info("Evaluating strategies: %s", ", ".join(prompt_templates.keys()))

        results_by_strategy: Dict[str, List[RunResult]] = {}

        for strategy_name, template in prompt_templates.items():
            logging.info("Starting strategy: %s", strategy_name)
            results_by_strategy[strategy_name] = test_prompt_strategy(
                strategy_name=strategy_name,
                prompt_template=template,
                dataset=dataset,
                api_key=api_key,
            )

        metrics = calculate_metrics(results_by_strategy)
        save_results(output_path, results_by_strategy, metrics)
        print_summary_table(metrics)

        logging.info("Evaluation complete. Results saved to: %s", output_path)

    except Exception as fatal_error:
        logging.exception("Fatal error while running evaluation: %s", fatal_error)
        raise


if __name__ == "__main__":
    main()
