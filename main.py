"""Demo runner for reasoning policy rollouts, self-consistency, GRPO, and distillation."""

from __future__ import annotations

import sys
from typing import List, Tuple

from reasoning.distillation import distill_student
from reasoning.grpo import train_grpo
from reasoning.inference import self_consistency_solve
from reasoning.policy import ReasoningPolicy
from reasoning.verifier import MathProblem, verify_rollout

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def evaluate_greedy(
    policy: ReasoningPolicy, problems: List[MathProblem]
) -> Tuple[float, float]:
    correct = 0
    total_reward = 0.0
    for prob in problems:
        trace, _, _ = policy.rollout(prob, greedy=True)
        reward, pred = verify_rollout(prob, trace)
        total_reward += reward
        if pred == prob.answer:
            correct += 1
    return correct / len(problems), total_reward / len(problems)


def main() -> None:
    problems = [
        MathProblem(12, 7, "+"),
        MathProblem(19, 8, "+"),
        MathProblem(25, 9, "-"),
        MathProblem(42, 17, "-"),
        MathProblem(6, 7, "*"),
        MathProblem(8, 9, "*"),
    ]

    base_policy = ReasoningPolicy(prior_cot_logit=-0.4, prior_acc_bias=0.35, seed=99)
    base_policy.step_logits["+"] = [0.4, 0.5, 0.35, 0.45, 0.2]
    base_policy.step_logits["-"] = [0.2, 0.55, 0.30, 0.40, 0.2]
    base_policy.step_logits["*"] = [0.3, 0.45, 0.25, 0.50, 0.25]

    greedy_acc_before, greedy_rew_before = evaluate_greedy(base_policy, problems)

    sc_correct = 0
    for prob in problems:
        sc_pred, _ = self_consistency_solve(
            base_policy, prob, n_samples=15, temperature=0.8
        )
        if sc_pred == prob.answer:
            sc_correct += 1
    sc_acc = sc_correct / len(problems)

    trained_policy = base_policy.clone()
    reward_hist = train_grpo(
        trained_policy, problems, epochs=45, group_size=10, lr=0.4, kl_beta=0.02
    )
    grpo_acc, grpo_rew = evaluate_greedy(trained_policy, problems)

    student_policy = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=7)
    final_kl = distill_student(
        trained_policy, student_policy, problems, epochs=50, lr=0.45
    )
    student_acc, student_rew = evaluate_greedy(student_policy, problems)

    sample_trace, _, _ = student_policy.rollout(problems[0], greedy=True)
    print("Base Greedy:", f"acc={greedy_acc_before:.2f}, reward={greedy_rew_before:.3f}")
    print("Self-Consistency (N=15):", f"acc={sc_acc:.2f}")
    print(
        f"GRPO Training Reward: epoch 1 = {reward_hist[0]:.3f} -> "
        f"epoch {len(reward_hist)} = {reward_hist[-1]:.3f}"
    )
    print("GRPO Greedy:", f"acc={grpo_acc:.2f}, reward={grpo_rew:.3f}")
    print(
        "Distilled Student:",
        f"acc={student_acc:.2f}, reward={student_rew:.3f}, KL={final_kl:.5f}",
    )
    print(f"Sample Student Trace ({problems[0].prompt}): {sample_trace}")


if __name__ == "__main__":
    main()
