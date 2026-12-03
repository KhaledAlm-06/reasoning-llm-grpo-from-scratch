"""End-to-end runner for reasoning rollouts, self-consistency, GRPO, and distillation."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

from reasoning.distillation import distill_student
from reasoning.grpo import train_grpo
from reasoning.inference import self_consistency_solve
from reasoning.policy import ReasoningPolicy
from reasoning.verifier import MathProblem, verify_rollout

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


@dataclass(frozen=True)
class PipelineResult:
    """Metrics and sample output collected across all four evaluation stages."""

    base_greedy_acc: float
    base_greedy_reward: float
    sc_acc: float
    reward_history: List[float]
    teacher_acc: float
    teacher_reward: float
    student_acc: float
    student_reward: float
    distill_kl: float
    sample_prompt: str
    sample_trace: str


def default_problems() -> List[MathProblem]:
    """Return the standard arithmetic benchmark suite across +, -, and *."""
    return [
        MathProblem(12, 7, "+"),
        MathProblem(19, 8, "+"),
        MathProblem(25, 9, "-"),
        MathProblem(42, 17, "-"),
        MathProblem(6, 7, "*"),
        MathProblem(8, 9, "*"),
    ]


def make_weak_base_policy(seed: int = 99) -> ReasoningPolicy:
    """Build an under-trained base policy that skips <think> and mis-ranks offsets."""
    policy = ReasoningPolicy(prior_cot_logit=-0.4, prior_acc_bias=0.35, seed=seed)
    policy.step_logits["+"] = [0.4, 0.5, 0.35, 0.45, 0.2]
    policy.step_logits["-"] = [0.2, 0.55, 0.30, 0.40, 0.2]
    policy.step_logits["*"] = [0.3, 0.45, 0.25, 0.50, 0.25]
    return policy


def evaluate_greedy(
    policy: ReasoningPolicy, problems: List[MathProblem]
) -> Tuple[float, float]:
    """Evaluate greedy rollout accuracy and mean verifier reward."""
    if not problems:
        return 0.0, 0.0

    correct = 0
    total_reward = 0.0
    for prob in problems:
        trace, _, _ = policy.rollout(prob, greedy=True)
        reward, pred = verify_rollout(prob, trace)
        total_reward += reward
        if pred == prob.answer:
            correct += 1
    return correct / len(problems), total_reward / len(problems)


def evaluate_self_consistency(
    policy: ReasoningPolicy,
    problems: List[MathProblem],
    n_samples: int = 15,
    temperature: float = 0.8,
) -> float:
    """Evaluate accuracy using format-weighted self-consistency voting."""
    if not problems:
        return 0.0

    correct = 0
    for prob in problems:
        pred, _ = self_consistency_solve(
            policy, prob, n_samples=n_samples, temperature=temperature
        )
        if pred == prob.answer:
            correct += 1
    return correct / len(problems)


def run_pipeline(
    problems: Optional[List[MathProblem]] = None,
    n_sc_samples: int = 15,
    sc_temperature: float = 0.8,
    grpo_epochs: int = 45,
    grpo_group_size: int = 10,
    grpo_lr: float = 0.4,
    grpo_kl_beta: float = 0.02,
    distill_epochs: int = 50,
    distill_lr: float = 0.45,
) -> PipelineResult:
    """Run base greedy, self-consistency, GRPO training, and distillation end-to-end."""
    bench = problems if problems is not None else default_problems()
    base_policy = make_weak_base_policy()

    base_acc, base_rew = evaluate_greedy(base_policy, bench)
    sc_acc = evaluate_self_consistency(
        base_policy, bench, n_samples=n_sc_samples, temperature=sc_temperature
    )

    teacher = base_policy.clone()
    reward_hist = train_grpo(
        teacher,
        bench,
        epochs=grpo_epochs,
        group_size=grpo_group_size,
        lr=grpo_lr,
        kl_beta=grpo_kl_beta,
    )
    teacher_acc, teacher_rew = evaluate_greedy(teacher, bench)

    student = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=7)
    final_kl = distill_student(
        teacher, student, bench, epochs=distill_epochs, lr=distill_lr
    )
    student_acc, student_rew = evaluate_greedy(student, bench)

    sample_prob = bench[0]
    sample_trace, _, _ = student.rollout(sample_prob, greedy=True)

    return PipelineResult(
        base_greedy_acc=base_acc,
        base_greedy_reward=base_rew,
        sc_acc=sc_acc,
        reward_history=reward_hist,
        teacher_acc=teacher_acc,
        teacher_reward=teacher_rew,
        student_acc=student_acc,
        student_reward=student_rew,
        distill_kl=final_kl,
        sample_prompt=sample_prob.prompt,
        sample_trace=sample_trace,
    )


def main() -> None:
    result = run_pipeline()

    assert result.teacher_reward > result.base_greedy_reward + 0.3, (
        "GRPO should strongly boost average reward"
    )
    assert result.teacher_acc == 1.0, (
        f"Expected 100% greedy accuracy after GRPO, got {result.teacher_acc}"
    )
    assert result.student_acc == 1.0, (
        f"Distilled student should match teacher accuracy, got {result.student_acc}"
    )
    assert result.distill_kl < 0.05, (
        f"Expected low distillation KL divergence, got {result.distill_kl:.4f}"
    )

    print("=== A Reasoning Model (Self-Consistency + GRPO + Distillation) Passed ===")
    print(
        f"Base Greedy:         acc={result.base_greedy_acc:.2f}, "
        f"reward={result.base_greedy_reward:.3f}"
    )
    print(f"Self-Consistency:    acc={result.sc_acc:.2f} (N=15)")
    print(
        f"GRPO Training:       epoch 1 = {result.reward_history[0]:.3f} -> "
        f"epoch {len(result.reward_history)} = {result.reward_history[-1]:.3f}"
    )
    print(
        f"GRPO Teacher Greedy: acc={result.teacher_acc:.2f}, "
        f"reward={result.teacher_reward:.3f}"
    )
    print(
        f"Distilled Student:   acc={result.student_acc:.2f}, "
        f"reward={result.student_reward:.3f}, KL={result.distill_kl:.5f}"
    )
    print(f"Sample Student Trace ({result.sample_prompt}): {result.sample_trace}")


if __name__ == "__main__":
    main()
