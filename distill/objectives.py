"""Distillation objectives for rejection-state online distillation.

The three losses mirror the ones used by the PDP student model in
``trains/multiTask/MMPromptModel.py`` and are provided here as standalone
functions so that they can be reused by the speculative-decoding OPD training
loop without pulling in the multimodal model code.

* SCD  - sample-level contrastive distillation: pull the student representation
         of a sample towards its teacher representation and push it away from
         teacher representations of other samples.
* NCD  - similarity consistency distillation (SaCo): align the pairwise
         similarity matrices of two representation views.
* STDL - soft-target distillation: KL divergence between temperature-scaled
         student and teacher logits, plus optional hard-label MSE.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def sample_level_contrastive_distillation_loss(
    teacher_representations: torch.Tensor,
    student_representations: torch.Tensor,
    eta: float = 0.5,
) -> torch.Tensor:
    """Sample-level contrastive distillation (SCD).

    Args:
        teacher_representations: ``(N, D)`` target representations.
        student_representations: ``(N, D)`` draft/student representations.
        eta: margin for the negative pairs.
    """
    if student_representations.shape != teacher_representations.shape:
        raise ValueError(
            "student and teacher representations must have the same shape, got "
            f"{tuple(student_representations.shape)} vs {tuple(teacher_representations.shape)}"
        )
    n = student_representations.size(0)
    if n < 2:
        # No negative pairs are available; fall back to the positive term.
        return torch.sum((student_representations - teacher_representations) ** 2, dim=-1).mean()

    # Pairwise distances: student[i] vs teacher[j].
    diff = student_representations.unsqueeze(1) - teacher_representations.unsqueeze(0)  # (N, N, D)
    distances = torch.norm(diff, p=2, dim=-1)  # (N, N)

    eye = torch.eye(n, dtype=torch.bool, device=distances.device)
    pos = distances[eye]  # (N,)
    neg = distances[~eye]  # (N * (N - 1),)

    pos_loss = (pos ** 2).sum()
    neg_loss = (torch.clamp(eta - neg, min=0) ** 2).sum()
    total_pairs = n * (n - 1)
    return (pos_loss + neg_loss) / total_pairs


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1, eps=1e-8)


def similarity_consistency_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Similarity consistency distillation (NCD / SaCo loss).

    Both inputs may be ``(N, D)`` or ``(L, N, D)``; the cosine-similarity
    matrices are computed over the sample dimension (``-2``) and their L1
    distance is minimised.
    """
    if a.shape != b.shape:
        raise ValueError(f"views must have the same shape, got {tuple(a.shape)} vs {tuple(b.shape)}")
    a = _l2_normalize(a)
    b = _l2_normalize(b)
    sim_a = torch.matmul(a, a.transpose(-1, -2))
    sim_b = torch.matmul(b, b.transpose(-1, -2))
    return torch.mean(torch.abs(sim_a - sim_b))


def soft_target_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Soft-target distillation loss (STDL) for classification-style logits.

    ``alpha`` weights the KL term against the hard-label MSE term; when
    ``labels`` is ``None`` only the KL term is returned.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher logits must have the same shape, got "
            f"{tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}"
        )
    log_p = F.log_softmax(teacher_logits / temperature, dim=-1)
    p = F.softmax(student_logits / temperature, dim=-1)
    kl = F.kl_div(log_p, p, reduction="batchmean") * (temperature ** 2)
    if labels is None:
        return kl
    hard = F.mse_loss(student_logits.squeeze(-1), labels.reshape(-1).float())
    return alpha * kl + (1.0 - alpha) * hard


def rejected_state_scd_loss(
    teacher_hidden: torch.Tensor,
    student_hidden: torch.Tensor,
    rejected_mask: torch.Tensor,
    eta: float = 0.5,
) -> torch.Tensor:
    """Apply SCD only on rejected positions.

    Args:
        teacher_hidden: ``(B, K, D)`` target hidden states (or ``(M, D)``).
        student_hidden: ``(B, K, D)`` draft hidden states (or ``(M, D)``).
        rejected_mask: ``(B, K)`` bool mask, True = rejected position (or ``(M,)``).
        eta: SCD margin.
    """
    if teacher_hidden.dim() == 3:
        teacher_hidden = teacher_hidden[rejected_mask]
        student_hidden = student_hidden[rejected_mask]
    elif rejected_mask.dim() != 1:
        raise ValueError("rejected_mask must be 1-D when hidden states are 2-D")
    if teacher_hidden.numel() == 0:
        return student_hidden.sum() * 0.0
    return sample_level_contrastive_distillation_loss(teacher_hidden, student_hidden, eta=eta)
