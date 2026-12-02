import unittest

from reasoning.distillation import distill_student
from reasoning.grpo import train_grpo
from reasoning.policy import ReasoningPolicy
from reasoning.verifier import MathProblem, verify_rollout


def _benchmark_problems() -> list[MathProblem]:
    return [
        MathProblem(12, 7, "+"),
        MathProblem(19, 8, "+"),
        MathProblem(25, 9, "-"),
        MathProblem(42, 17, "-"),
        MathProblem(6, 7, "*"),
        MathProblem(8, 9, "*"),
    ]


def _make_teacher(problems: list[MathProblem]) -> ReasoningPolicy:
    teacher = ReasoningPolicy(prior_cot_logit=-0.4, prior_acc_bias=0.35, seed=99)
    teacher.step_logits["+"] = [0.4, 0.5, 0.35, 0.45, 0.2]
    teacher.step_logits["-"] = [0.2, 0.55, 0.30, 0.40, 0.2]
    teacher.step_logits["*"] = [0.3, 0.45, 0.25, 0.50, 0.25]
    train_grpo(teacher, problems, epochs=45, group_size=10, lr=0.4, kl_beta=0.02)
    return teacher


class TestDistillStudent(unittest.TestCase):
    def test_distillation_converges_and_transfers_accuracy(self) -> None:
        problems = _benchmark_problems()
        teacher = _make_teacher(problems)
        student = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=7)

        initial_kl = sum(
            teacher.kl_divergence(student, op) for op in ("+", "-", "*")
        ) / 3.0
        final_kl = distill_student(
            teacher, student, problems, epochs=50, lr=0.45, temperature=1.5
        )

        self.assertLess(final_kl, 0.05)
        self.assertLess(final_kl, initial_kl)

        for prob in problems:
            trace, _, _ = student.rollout(prob, greedy=True)
            reward, pred = verify_rollout(prob, trace)
            self.assertEqual(pred, prob.answer)
            self.assertEqual(reward, 1.0)
            self.assertIn("<think>", trace)

    def test_distillation_only_updates_operators_present_in_problems(self) -> None:
        problems = [MathProblem(3, 4, "+")]
        teacher = ReasoningPolicy(prior_cot_logit=2.0, prior_acc_bias=2.0, seed=1)
        student = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=2)
        orig_minus_fmt = list(student.format_logits["-"])
        orig_minus_step = list(student.step_logits["-"])

        distill_student(teacher, student, problems, epochs=20, lr=0.4)

        self.assertGreater(student.format_logits["+"][1], student.format_logits["+"][0])
        self.assertEqual(student.format_logits["-"], orig_minus_fmt)
        self.assertEqual(student.step_logits["-"], orig_minus_step)

    def test_more_epochs_yields_lower_kl(self) -> None:
        problems = _benchmark_problems()
        teacher = _make_teacher(problems)

        s_short = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=7)
        s_long = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=7)

        kl_short = distill_student(teacher, s_short, problems, epochs=3, lr=0.4)
        kl_long = distill_student(teacher, s_long, problems, epochs=40, lr=0.4)

        self.assertLess(kl_long, kl_short)

    def test_empty_or_zero_epoch_inputs_no_op(self) -> None:
        teacher = ReasoningPolicy(prior_cot_logit=2.0, prior_acc_bias=2.0, seed=1)
        student = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=2)
        snapshot_fmt = {k: list(v) for k, v in student.format_logits.items()}

        self.assertEqual(distill_student(teacher, student, [], epochs=10), 0.0)
        self.assertEqual(
            distill_student(teacher, student, _benchmark_problems(), epochs=0), 0.0
        )
        self.assertEqual(student.format_logits, snapshot_fmt)


if __name__ == "__main__":
    unittest.main()
