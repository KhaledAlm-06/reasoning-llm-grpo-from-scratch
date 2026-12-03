import contextlib
import io
import unittest

import main as pipeline_main
from reasoning.distillation import distill_student
from reasoning.grpo import train_grpo
from reasoning.policy import ReasoningPolicy
from reasoning.verifier import MathProblem, verify_rollout


class TestReasoningPipelineIntegration(unittest.TestCase):
    def test_end_to_end_pipeline_stages(self) -> None:
        result = pipeline_main.run_pipeline()

        self.assertEqual(len(result.reward_history), 45)
        self.assertGreater(result.reward_history[-1], result.reward_history[0])
        self.assertGreaterEqual(result.sc_acc, result.base_greedy_acc)
        self.assertGreater(result.teacher_reward, result.base_greedy_reward + 0.3)
        self.assertEqual(result.teacher_acc, 1.0)
        self.assertEqual(result.teacher_reward, 1.0)
        self.assertEqual(result.student_acc, 1.0)
        self.assertEqual(result.student_reward, 1.0)
        self.assertLess(result.distill_kl, 0.05)

        first_prob = pipeline_main.default_problems()[0]
        reward, pred = verify_rollout(first_prob, result.sample_trace)
        self.assertEqual(pred, first_prob.answer)
        self.assertEqual(reward, 1.0)
        self.assertIn("<think>", result.sample_trace)
        self.assertIn("<answer>", result.sample_trace)

    def test_pipeline_generalizes_to_unseen_arithmetic_problems(self) -> None:
        train_probs = pipeline_main.default_problems()
        teacher = pipeline_main.make_weak_base_policy()
        train_grpo(teacher, train_probs, epochs=45, group_size=10, lr=0.4, kl_beta=0.02)

        student = ReasoningPolicy(prior_cot_logit=-1.0, prior_acc_bias=0.0, seed=7)
        distill_student(teacher, student, train_probs, epochs=50, lr=0.45)

        held_out = [
            MathProblem(101, 44, "+"),
            MathProblem(83, 29, "-"),
            MathProblem(13, 11, "*"),
        ]
        teacher_acc, teacher_rew = pipeline_main.evaluate_greedy(teacher, held_out)
        student_acc, student_rew = pipeline_main.evaluate_greedy(student, held_out)

        self.assertEqual(teacher_acc, 1.0)
        self.assertEqual(teacher_rew, 1.0)
        self.assertEqual(student_acc, 1.0)
        self.assertEqual(student_rew, 1.0)

    def test_evaluate_helpers_handle_empty_problem_list(self) -> None:
        policy = ReasoningPolicy(seed=1)
        self.assertEqual(pipeline_main.evaluate_greedy(policy, []), (0.0, 0.0))
        self.assertEqual(pipeline_main.evaluate_self_consistency(policy, []), 0.0)

    def test_main_cli_executes_cleanly(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pipeline_main.main()
        output = buf.getvalue()

        self.assertIn("Passed", output)
        self.assertIn("Base Greedy:", output)
        self.assertIn("Self-Consistency:", output)
        self.assertIn("GRPO Teacher Greedy:", output)
        self.assertIn("Distilled Student:", output)
        self.assertIn("<think>", output)


if __name__ == "__main__":
    unittest.main()
