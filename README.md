# A Reasoning Model (LLM with Inference-Time Scaling, GRPO, and Distillation)

- **Category:** AI Model
- **Language:** Python (Standard Library only)
- **Built from:** [Build Your Own X](https://github.com/codecrafters-io/build-your-own-x) ([Build your own AI Model](https://github.com/codecrafters-io/build-your-own-x#build-your-own-ai-model))
- **Specific Repo:** [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch) by Sebastian Raschka

A zero-dependency, pure-Python implementation of modern reasoning model pipelines, inspired by Sebastian Raschka's [`reasoning-from-scratch`](https://github.com/rasbt/reasoning-from-scratch). It demonstrates structured Chain-of-Thought rollouts, deterministic rule-based verification, inference-time scaling via self-consistency, Group Relative Policy Optimization (GRPO), and teacher-to-student knowledge distillation.

## What I Learned

- Why verifiable domains like arithmetic allow deterministic scoring of structured `<think>...</think><answer>...</answer>` rollouts without training a separate reward model.
- How inference-time scaling through format-weighted self-consistency majority voting lifts baseline accuracy before touching any model weights.
- How Group Relative Policy Optimization (GRPO) removes the separate critic network by normalizing rewards across a group of sampled rollouts per prompt, using clipped policy ratios and a KL penalty against a frozen reference policy to keep training stable.
- How temperature-scaled KL distillation transfers structured reasoning habits from an RL-aligned teacher policy into a student policy.

## Architecture & Key Components

- **Problem & Rule-Based Verifier (`reasoning/verifier.py`):**
  - `MathProblem` models arithmetic prompts (`+`, `-`, `*`) with exact ground-truth evaluation.
  - `verify_rollout` awards composite rewards: up to `0.2` for structured `<think>...</think><answer>...</answer>` formatting and `0.8` for mathematical correctness.
- **Factorized Reasoning Policy (`reasoning/policy.py`):**
  - `ReasoningPolicy` parameterizes operator-conditioned logits over format choice (direct answer vs. `<think>` reasoning trace) and arithmetic step offsets (`-2..+2`), supporting stochastic/greedy rollouts, exact action log-probabilities, cloning, and analytical KL divergence.
- **Inference-Time Scaling (`reasoning/inference.py`):**
  - `self_consistency_solve` samples `N` stochastic reasoning traces at a chosen temperature and aggregates predictions using format-weighted majority voting.
- **GRPO RL Trainer (`reasoning/grpo.py`):**
  - `train_grpo` optimizes the policy without a separate critic network by sampling groups of `G` rollouts per prompt, computing group-normalized advantages $A_i = (r_i - \mu_G) / (\sigma_G + \epsilon)$, applying PPO-style clipped policy-ratio updates, and regularizing against a frozen reference policy with a KL penalty.
- **Knowledge Distillation (`reasoning/distillation.py`):**
  - `distill_student` transfers the GRPO-trained teacher's temperature-scaled format and step distributions into a smaller or unaligned student policy via KL-matching updates.
- **End-to-End Evaluation Pipeline (`main.py`):**
  - `run_pipeline` and `main()` compare all four stages on a shared arithmetic suite: Base Greedy, Self-Consistency (`N=15`), GRPO Teacher Greedy, and Distilled Student Greedy.

## Project Structure

```text
.
├── main.py                  # End-to-end 4-stage pipeline runner & CLI summary
├── reasoning/
│   ├── __init__.py
│   ├── verifier.py          # MathProblem and <think>/<answer> rollout verifier
│   ├── policy.py            # Factorized softmax ReasoningPolicy
│   ├── inference.py         # Format-weighted self-consistency decoding
│   ├── grpo.py              # Critic-free GRPO trainer with KL regularization
│   └── distillation.py      # Temperature-scaled teacher-to-student distillation
└── tests/
    ├── test_verifier.py
    ├── test_policy.py
    ├── test_inference.py
    ├── test_grpo.py
    ├── test_distillation.py
    └── test_pipeline.py     # End-to-end integration tests
```

## Requirements

- Python 3.10+ (standard library only; no third-party packages required)

## How to Run

Run the end-to-end pipeline:

```bash
python main.py
```

Example output:

```text
=== A Reasoning Model (Self-Consistency + GRPO + Distillation) Passed ===
Base Greedy:         acc=0.00, reward=0.050
Self-Consistency:    acc=0.33 (N=15)
GRPO Training:       epoch 1 = 0.168 -> epoch 45 = 0.973
GRPO Teacher Greedy: acc=1.00, reward=1.000
Distilled Student:   acc=1.00, reward=1.000, KL=0.02281
Sample Student Trace (12 + 7): <think>decompose 12 + 7 -> 19</think> <answer>19</answer>
```

## Running Tests

Run the full unit and integration test suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
