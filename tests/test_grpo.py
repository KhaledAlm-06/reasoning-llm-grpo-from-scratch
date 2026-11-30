import unittest

from reasoning.grpo import train_grpo
from reasoning.policy import ReasoningPolicy
from reasoning.verifier import MathProblem, verify_rollout


def _make_weak_policy() -> ReasoningPolicy:
    policy = ReasoningPolicy(prior_cot_logit=-0.4, prior_acc_bias=0.35, seed=99)
    policy.step_logits["+"] = [0.4, 0.5, 0.35, 0.45, 0.2]
    policy.step_logits["-"] = [0.2, 0.55, 0.30, 0.40, 0.2]
    policy.step_logits["*"] = [0.3, 0.45, 0.25, 0.50, 0.25]
    return policy


def _benchmark_problems() -> list[MathProblem]:
    return [
        MathProblem(12, 7, "+"),
        MathProblem(19, 8, "+"),
        MathProblem(25, 9, "-"),
        MathProblem(42, 17, "-"),
        MathProblem(6, 7, "*"),
        MathProblem(8, 9, "*"),
    ]


def _greedy_metrics(policy: ReasoningPolicy, problems: list[MathProblem]) -> tuple[float, float]:
    correct = 0
    total_reward = 0.0
    for prob in problems:
        trace, _, _ = policy.rollout(prob, greedy=True)
        reward, pred = verify_rollout(prob, trace)
        total_reward += reward
        if pred == prob.answer:
            correct += 1
    return correct / len(problems), total_reward / len(problems)


class TestTrainGRPO(unittest.TestCase):
    def test_grpo_improves_reward_and_converges_to_full_accuracy(self) -> None:
        problems = _benchmark_problems()
        base = _make_weak_policy()
        acc_before, rew_before = _greedy_metrics(base, problems)

        policy = base.clone()
        history = train_grpo(
            policy, problems, epochs=45, group_size=10, lr=0.4, kl_beta=0.02
        )

        self.assertEqual(len(history), 45)
        self.assertTrue(all(0.0 <= r <= 1.0 for r in history))
        self.assertGreater(history[-1], history[0])

        acc_after, rew_after = _greedy_metrics(policy, problems)
        self.assertEqual(acc_after, 1.0)
        self.assertGreater(rew_after, rew_before + 0.3)
        self.assertGreaterEqual(acc_after, acc_before)

    def test_grpo_learns_structured_cot_format(self) -> None:
        problems = _benchmark_problems()
        policy = _make_weak_policy()

        train_grpo(policy, problems, epochs=45, group_size=10, lr=0.4, kl_beta=0.02)

        for op in ("+", "-", "*"):
            fmt_logits = policy.format_logits[op]
            self.assertGreater(fmt_logits[1], fmt_logits[0])
            step_logits = policy.step_logits[op]
            # Index 2 is offset 0 (exact arithmetic answer).
            self.assertEqual(max(range(len(step_logits)), key=lambda i: step_logits[i]), 2)

    def test_kl_regularization_limits_policy_drift(self) -> None:
        problems = _benchmark_problems()
        ref = _make_weak_policy()

        unreg = ref.clone()
        reg = ref.clone()

        train_grpo(unreg, problems, epochs=25, group_size=10, lr=0.4, kl_beta=0.0)
        train_grpo(reg, problems, epochs=25, group_size=10, lr=0.4, kl_beta=0.5)

        unreg_kl = sum(unreg.kl_divergence(ref, op) for op in ("+", "-", "*"))
        reg_kl = sum(reg.kl_divergence(ref, op) for op in ("+", "-", "*"))
        self.assertLess(reg_kl, unreg_kl)

    def test_empty_inputs_return_empty_history(self) -> None:
        policy = _make_weak_policy()
        self.assertEqual(train_grpo(policy, [], epochs=10), [])
        self.assertEqual(train_grpo(policy, _benchmark_problems(), epochs=0), [])


if __name__ == "__main__":
    unittest.main()
