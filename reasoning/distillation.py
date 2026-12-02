"""Knowledge distillation from a verified teacher policy to a student policy."""

from __future__ import annotations

import math
from typing import List

from .policy import ReasoningPolicy
from .verifier import MathProblem


def distill_student(
    teacher: ReasoningPolicy,
    student: ReasoningPolicy,
    problems: List[MathProblem],
    epochs: int = 40,
    lr: float = 0.4,
    temperature: float = 1.5,
) -> float:
    """Distill temperature-scaled teacher format and step distributions into a student."""
    if not problems or epochs <= 0:
        return 0.0

    ops = sorted({p.op for p in problems})
    final_kl = 0.0

    for _ in range(epochs):
        kl_sum = 0.0
        for op in ops:
            heads = (
                (teacher.format_logits[op], student.format_logits[op]),
                (teacher.step_logits[op], student.step_logits[op]),
            )
            for t_logits, s_logits in heads:
                t_probs = teacher.softmax(t_logits, temperature)
                s_probs = student.softmax(s_logits, temperature)
                for idx, (t_p, s_p) in enumerate(zip(t_probs, s_probs)):
                    s_logits[idx] += lr * (t_p - s_p)
                    kl_sum += t_p * math.log(max(1e-12, t_p) / max(1e-12, s_p))

        final_kl = kl_sum / len(ops)

    return final_kl
