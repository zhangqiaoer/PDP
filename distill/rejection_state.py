"""Rejection-state container for speculative decoding online distillation.

A speculative decoding step lets the draft model propose ``K`` tokens; the
target model verifies them in a single forward pass and accepts a prefix of
length ``a`` (``0 <= a <= K``).  Every position after ``a`` is rejected.  The
target hidden states of those rejected positions have already been computed
during verification and are the training signal for on-policy distillation
(OPD), e.g. DNeo / DFlow style draft-model updates.

One ``RejectionState`` stores everything produced by one verification step:

    token_ids      (K,)      draft tokens proposed at each position
    positions      (K,)      absolute positions in the sequence
    accepted       (K,)      bool, True = accepted, False = rejected
    hidden_states  (K, D)    target hidden states at the proposed positions
    target_logits  (K, V)    optional target logits (for soft-target KD)
    sample_id      int       optional request / sample identifier
    step           int       optional decoding step index
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class RejectionState:
    token_ids: torch.Tensor
    positions: torch.Tensor
    accepted: torch.Tensor
    hidden_states: torch.Tensor
    target_logits: Optional[torch.Tensor] = None
    sample_id: int = 0
    step: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def validate(self) -> Dict[str, Any]:
        """Check the token / position / accept-mask / hidden-state correspondence.

        Returns a JSON-serialisable report.  Raises ``ValueError`` when the
        state is inconsistent, so that both the exporter and the training side
        can fail fast on malformed data.
        """
        if not isinstance(self.token_ids, torch.Tensor):
            raise ValueError("token_ids must be a torch.Tensor")
        if self.token_ids.dim() != 1:
            raise ValueError(f"token_ids must be 1-D, got shape {tuple(self.token_ids.shape)}")
        k = self.token_ids.numel()

        if self.positions.dim() != 1 or self.positions.numel() != k:
            raise ValueError(
                f"positions must be 1-D with {k} elements, got shape {tuple(self.positions.shape)}"
            )
        if self.accepted.dim() != 1 or self.accepted.numel() != k:
            raise ValueError(
                f"accepted must be 1-D with {k} elements, got shape {tuple(self.accepted.shape)}"
            )
        if self.accepted.dtype != torch.bool:
            raise ValueError(f"accepted must be torch.bool, got {self.accepted.dtype}")
        if self.hidden_states.dim() != 2 or self.hidden_states.shape[0] != k:
            raise ValueError(
                f"hidden_states must be (K, D) with K={k}, got shape {tuple(self.hidden_states.shape)}"
            )
        if self.hidden_states.shape[1] <= 0:
            raise ValueError("hidden_states must have a positive hidden dimension")
        if not torch.isfinite(self.hidden_states).all():
            raise ValueError("hidden_states contain NaN or Inf")

        if k > 1:
            diffs = self.positions[1:].to(torch.long) - self.positions[:-1].to(torch.long)
            if (diffs <= 0).any():
                raise ValueError("positions must be strictly increasing")

        accepted_cpu = self.accepted.to(torch.bool).cpu()
        # Speculative decoding accepts a prefix: once a token is rejected,
        # every later position in the same verification step is rejected too.
        seen_reject = False
        for flag in accepted_cpu.tolist():
            if not flag:
                seen_reject = True
            elif seen_reject:
                raise ValueError("accepted mask is not a prefix: an accepted token follows a rejected one")

        if self.target_logits is not None:
            if self.target_logits.dim() != 2 or self.target_logits.shape[0] != k:
                raise ValueError(
                    f"target_logits must be (K, V) with K={k}, got shape {tuple(self.target_logits.shape)}"
                )
            if not torch.isfinite(self.target_logits).all():
                raise ValueError("target_logits contain NaN or Inf")

        num_accepted = int(accepted_cpu.sum().item())
        num_rejected = k - num_accepted
        return {
            "valid": True,
            "sample_id": int(self.sample_id),
            "step": int(self.step),
            "num_tokens": k,
            "num_accepted": num_accepted,
            "num_rejected": num_rejected,
            "accept_rate": (num_accepted / k) if k else 0.0,
            "hidden_dim": int(self.hidden_states.shape[1]),
            "has_rejected": num_rejected > 0,
            "has_logits": self.target_logits is not None,
            "positions": [int(p) for p in self.positions.cpu().tolist()],
            "accepted_mask": [bool(x) for x in accepted_cpu.tolist()],
        }

    # ------------------------------------------------------------------ #
    # Convenience accessors
    # ------------------------------------------------------------------ #
    def rejected_mask(self) -> torch.Tensor:
        return ~self.accepted.to(torch.bool)

    def rejected_hidden_states(self) -> torch.Tensor:
        return self.hidden_states[self.rejected_mask()]

    def rejected_token_ids(self) -> torch.Tensor:
        return self.token_ids[self.rejected_mask()]

    def summary(self) -> str:
        r = self.validate()
        return (
            f"sample={r['sample_id']} step={r['step']} tokens={r['num_tokens']} "
            f"accepted={r['num_accepted']} rejected={r['num_rejected']} "
            f"accept_rate={r['accept_rate']:.3f} hidden_dim={r['hidden_dim']}"
        )


# ---------------------------------------------------------------------- #
# Serialization
# ---------------------------------------------------------------------- #
def save_state(state: RejectionState, path: str) -> None:
    """Serialize a ``RejectionState`` to a ``.pt`` file."""
    state.validate()
    torch.save(
        {
            "token_ids": state.token_ids.detach().cpu(),
            "positions": state.positions.detach().cpu(),
            "accepted": state.accepted.detach().cpu().to(torch.bool),
            "hidden_states": state.hidden_states.detach().cpu(),
            "target_logits": None if state.target_logits is None else state.target_logits.detach().cpu(),
            "sample_id": int(state.sample_id),
            "step": int(state.step),
            "meta": state.meta,
        },
        path,
    )


def load_state(path: str) -> RejectionState:
    """Load a ``RejectionState`` from a ``.pt`` file produced by ``save_state``."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "hidden_states" not in payload:
        raise ValueError(f"{path} does not contain a rejection state")
    return RejectionState(
        token_ids=payload["token_ids"],
        positions=payload["positions"],
        accepted=payload["accepted"],
        hidden_states=payload["hidden_states"],
        target_logits=payload.get("target_logits"),
        sample_id=int(payload.get("sample_id", 0)),
        step=int(payload.get("step", 0)),
        meta=payload.get("meta", {}),
    )


# ---------------------------------------------------------------------- #
# Batching
# ---------------------------------------------------------------------- #
def collate_states(states: List[RejectionState]) -> Dict[str, Any]:
    """Pad a list of rejection states into one training batch.

    Returns a dict with padded tensors and a boolean ``valid_mask`` so that
    padded positions are ignored by the losses.
    """
    if not states:
        raise ValueError("collate_states requires at least one state")

    max_len = max(s.token_ids.numel() for s in states)
    hidden_dim = states[0].hidden_states.shape[1]
    batch = len(states)

    token_ids = torch.zeros(batch, max_len, dtype=torch.long)
    positions = torch.zeros(batch, max_len, dtype=torch.long)
    accepted = torch.zeros(batch, max_len, dtype=torch.bool)
    hidden_states = torch.zeros(batch, max_len, hidden_dim)
    valid_mask = torch.zeros(batch, max_len, dtype=torch.bool)
    has_logits = all(s.target_logits is not None for s in states)
    target_logits = None
    if has_logits:
        vocab = states[0].target_logits.shape[1]
        target_logits = torch.zeros(batch, max_len, vocab)

    for i, s in enumerate(states):
        k = s.token_ids.numel()
        token_ids[i, :k] = s.token_ids.to(torch.long)
        positions[i, :k] = s.positions.to(torch.long)
        accepted[i, :k] = s.accepted.to(torch.bool)
        hidden_states[i, :k] = s.hidden_states
        valid_mask[i, :k] = True
        if has_logits:
            target_logits[i, :k] = s.target_logits

    return {
        "token_ids": token_ids,
        "positions": positions,
        "accepted": accepted,
        "rejected_mask": valid_mask & ~accepted,
        "hidden_states": hidden_states,
        "target_logits": target_logits,
        "valid_mask": valid_mask,
    }
