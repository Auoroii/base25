from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.losses import supervised_clean_noisy_contrastive_loss


def _run_case(
    labels: torch.Tensor,
    *,
    include_student_student: bool,
    include_teacher_teacher: bool,
) -> None:
    batch_size = int(labels.shape[0])
    hidden_size = 16
    student_repr = torch.randn(batch_size, hidden_size, requires_grad=True)
    teacher_repr = torch.randn(batch_size, hidden_size, requires_grad=True)
    projection_head = nn.Sequential(
        nn.Linear(hidden_size, hidden_size),
        nn.GELU(),
        nn.Linear(hidden_size, 8),
    )

    loss = supervised_clean_noisy_contrastive_loss(
        student_repr=student_repr,
        teacher_repr=teacher_repr,
        labels=labels,
        projection_head=projection_head,
        temperature=0.1,
        teacher_detach=True,
        include_student_student=include_student_student,
        include_teacher_teacher=include_teacher_teacher,
    )
    if not torch.isfinite(loss):
        raise AssertionError(f"CN-SupCon loss is not finite: {loss}")
    loss.backward()
    if student_repr.grad is None or not torch.isfinite(student_repr.grad).all():
        raise AssertionError("Student representations did not receive finite gradients.")
    if teacher_repr.grad is not None:
        raise AssertionError("Detached teacher representations received gradients.")
    if not any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in projection_head.parameters()
    ):
        raise AssertionError("Projection head did not receive finite gradients.")


def main() -> None:
    torch.manual_seed(7)
    imbalanced_labels = torch.tensor([0, 0, 0, 1, 2, 2], dtype=torch.long)
    _run_case(
        imbalanced_labels,
        include_student_student=False,
        include_teacher_teacher=False,
    )
    _run_case(
        imbalanced_labels,
        include_student_student=True,
        include_teacher_teacher=False,
    )
    _run_case(
        imbalanced_labels,
        include_student_student=True,
        include_teacher_teacher=True,
    )
    _run_case(
        torch.tensor([0, 1, 2, 3], dtype=torch.long),
        include_student_student=True,
        include_teacher_teacher=True,
    )
    print("Clean-noisy SupCon smoke test passed.")


if __name__ == "__main__":
    main()
