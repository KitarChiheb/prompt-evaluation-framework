# Prompt Evaluation Framework

A production-style, educational framework for comparing prompting strategies on math word problems using **OpenRouter** and a rotation of free, reasoning-oriented models (StepFun Step 3.5 Flash, DeepSeek R1-0528, Qwen3 235B Thinking, Microsoft Phi-4 Reasoning).

## Project Objective

This project evaluates how different prompt designs impact response quality and token efficiency. It compares:

1. **Zero-shot prompting**
2. **Few-shot prompting**
3. **Few-shot + brief Chain-of-Thought style prompting**

The framework computes quantitative metrics so you can make strategy decisions with data, not guesswork.

---

## Folder Structure

```text
prompt-evaluation-framework/
├── prompts/
│   ├── zero_shot.txt
│   ├── few_shot.txt
│   └── few_shot_cot.txt
├── dataset.json
├── evaluator.py
├── results.json
├── .env
├── requirements.txt
└── README.md
```

---

## Prompt Strategies Being Compared

### 1) zero_shot.txt
Direct instruction: solve and return only the final answer.

### 2) few_shot.txt
Provides two solved examples, then asks the model to solve a new problem.

### 3) few_shot_cot.txt
Provides two examples with reasoning. For the target problem, asks for:
- Final numeric answer
- Brief one-sentence justification

---

## Metrics Explained

For each strategy, the evaluator computes:

1. **Accuracy**
   - Formula: `correct_predictions / total_questions`
   - Shows how often answers match the expected result.

2. **Average Tokens**
   - Formula: `sum(total_tokens_per_run) / total_questions`
   - Uses OpenRouter usage metadata (`prompt_tokens + completion_tokens`).

3. **Efficiency Score**
   - Formula: `accuracy / average_tokens`
   - Higher values indicate better correctness per token spent.

---

## Setup and Run

### 1) Create and activate a virtual environment (recommended)

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

### 3) Configure environment variables

Edit `.env` and set your key:

```env
OPENROUTER_API_KEY=your_real_openrouter_key
```

### 4) Run the evaluator

```powershell
python evaluator.py
```

---

## What the Script Does

1. Loads API key from `.env`
2. Loads `dataset.json` (15 math word problems)
3. Loads all 3 prompt templates
4. Evaluates every dataset item with every strategy
5. Captures per-run details:
   - Raw LLM response
   - Parsed numeric answer
   - Correctness
   - Input/output/total token usage
   - Any per-item API errors
6. Computes aggregate metrics per strategy
7. Saves full output to `results.json`
8. Prints summary table in the console

---

## Sample Results Interpretation

If your output shows:

- **few_shot** has higher accuracy than **zero_shot**, examples are likely helping pattern recognition.
- **few_shot_cot** has best accuracy but much higher token usage, it may be better quality but less cost-efficient.
- **zero_shot** has lower accuracy but smallest token footprint, it may be useful in high-throughput/low-cost scenarios.

Use the **efficiency score** to compare quality-per-token when cost matters.

---

## Key Findings

Latest evaluation (15 math word problems, OpenRouter free-tier rotation):

- **Best accuracy strategy:** all three prompts hit 100% (15/15 correct), so accuracy alone doesn’t differentiate them on this dataset.
- **Best efficiency strategy:** **zero_shot** at ~206 tokens/run with an efficiency score of **0.004843**, outperforming few_shot (0.003767) and few_shot_cot (0.000923).
- **Biggest tradeoff observed:** **few_shot_cot** consumed ~1,084 tokens/run—more than 5× zero_shot—for the same accuracy. Its reasoning justifications aren’t needed for these medium-difficulty problems.
- **Next experiments to try:** stress-test few_shot and CoT on harder multi-step problems, cap reasoning token budgets, or mix in cost-aware routing (e.g., fall back to CoT only when zero-shot confidence drops).

---

## Notes on Reliability and Best Practices

- The evaluator includes retry logic for transient API/network failures.
- Failures on individual items do not stop the full experiment.
- Token usage is sourced directly from provider metadata when available.
- Numeric-answer extraction is normalized (e.g., `12.0` equals `12`) for fair comparison.

---

## Future Improvements (Optional)

1. Add multiple model backends for cross-model analysis.
2. Add confidence intervals with repeated runs.
3. Add richer correctness checks for non-numeric tasks.
4. Export summary metrics to CSV for plotting.
