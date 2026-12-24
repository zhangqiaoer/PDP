"""Rejection-state online distillation (OPD) utilities.

This package exposes the rejection-state data structure used by speculative
decoding online distillation, its validation helpers, and the distillation
objectives (SCD / NCD / soft-target KD) used throughout the repository.
"""

from distill.rejection_state import (
    RejectionState,
    collate_states,
    load_state,
    save_state,
)
from distill.objectives import (
    rejected_state_scd_loss,
    sample_level_contrastive_distillation_loss,
    similarity_consistency_loss,
    soft_target_distillation_loss,
)

__all__ = [
    "RejectionState",
    "collate_states",
    "load_state",
    "save_state",
    "rejected_state_scd_loss",
    "sample_level_contrastive_distillation_loss",
    "similarity_consistency_loss",
    "soft_target_distillation_loss",
]
