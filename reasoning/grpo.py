"""Group Relative Policy Optimization (GRPO) trainer without a critic network."""

from __future__ import annotations

import math
from typing import List

from .policy import ReasoningPolicy
from .verifier import MathProblem, verify_rollout


def train_grpo(
    policy: ReasoningPolicy,
    problems: List[MathProblem],
    epochs: int = 35,
    group_size: int = 8,
    lr: float = 0.35,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> List[float]:
    """Optimize a reasoning policy using GRPO with group-normalized advantages and KL penalty."""
    if not problems or epochs <= 0 or group_size <= 0:
        return []

    ref_policy = policy.clone()
    reward_history: List[float] = []

    for _ in range(epochs):
        total_reward = 0.0
        for prob in problems:
            old_policy = policy.clone()
            rollouts = []
            for _ in range(group_size):
                trace, action, old_lp = old_policy.rollout(
                    prob, temperature=1.0, greedy=False
                )
                reward, _ = verify_rollout(prob, trace)
                rollouts.append((action, old_lp, reward))
                total_reward += reward

            rewards = [r[2] for r in rollouts]
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            std_r = math.sqrt(var_r) + 1e-8

            fmt_probs = policy.softmax(policy.format_logits[prob.op])
            step_probs = policy.softmax(policy.step_logits[prob.op])
            ref_fmt_probs = ref_policy.softmax(ref_policy.format_logits[prob.op])
            ref_step_probs = ref_policy.softmax(ref_policy.step_logits[prob.op])

            fmt_grad = [0.0, 0.0]
            step_grad = [0.0] * len(policy.OFFSETS)

            for (fmt_idx, off_idx), old_lp, reward in rollouts:
                adv = (reward - mean_r) / std_r
                cur_lp = policy.action_log_prob(prob.op, (fmt_idx, off_idx))
                ratio = math.exp(max(-10.0, min(10.0, cur_lp - old_lp)))
                clipped = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
                # Gradient flows only when the unclipped surrogate is <= clipped surrogate.
                eff_weight = adv * ratio if (ratio * adv <= clipped * adv) else 0.0

                for i in range(2):
                    ind = 1.0 if i == fmt_idx else 0.0
                    fmt_grad[i] += eff_weight * (ind - fmt_probs[i]) / group_size
                for j in range(len(step_grad)):
                    ind = 1.0 if j == off_idx else 0.0
                    step_grad[j] += eff_weight * (ind - step_probs[j]) / group_size

            # Pull updated probabilities back toward the frozen reference policy.
            for i in range(2):
                kl_g = (
                    kl_beta
                    * fmt_probs[i]
                    * (
                        math.log(max(1e-12, fmt_probs[i]) / max(1e-12, ref_fmt_probs[i]))
                        + 1.0
                    )
                )
                policy.format_logits[prob.op][i] += lr * (fmt_grad[i] - kl_g)
            for j in range(len(step_grad)):
                kl_g = (
                    kl_beta
                    * step_probs[j]
                    * (
                        math.log(max(1e-12, step_probs[j]) / max(1e-12, ref_step_probs[j]))
                        + 1.0
                    )
                )
                policy.step_logits[prob.op][j] += lr * (step_grad[j] - kl_g)

        reward_history.append(total_reward / (len(problems) * group_size))

    return reward_history
