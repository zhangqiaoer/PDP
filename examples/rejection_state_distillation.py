"""Minimal training loop for rejection-state distillation.

Runs entirely on synthetic tensors and requires no pretrained checkpoint or
external inference engine.  It mirrors the data path of speculative decoding:

    draft proposes K tokens
        -> target verifies them in one forward pass
        -> accepted prefix / rejected suffix
        -> RejectionState {token_ids, positions, accepted, hidden_states, logits}
        -> draft model is updated with the rejection-state distillation losses
        -> next round uses the updated draft (on-policy)

``propose_and_verify`` is the only place that knows how states are produced.
In a real integration it is replaced by the vLLM hidden-state export hook and
the Speculators training loop; the state structure, validator and losses stay
unchanged.

Usage:
    python examples/rejection_state_distillation.py --steps 60
    python scripts/check_rejection_state.py results/rejection_state/state_last.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.paths import RESULTS_ROOT  # noqa: E402
from distill import (  # noqa: E402
    RejectionState,
    collate_states,
    rejected_state_scd_loss,
    save_state,
    similarity_consistency_loss,
    soft_target_distillation_loss,
)


class _LM(nn.Module):
    """Tiny toy language model used for both target and draft."""

    def __init__(self, vocab_size: int, hidden_dim: int, max_pos: int = 256):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.pos_emb = nn.Embedding(max_pos, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor):
        h = torch.tanh(self.proj(self.token_emb(token_ids) + self.pos_emb(positions)))
        return h, self.head(h)


def propose_and_verify(
    draft: _LM,
    target: _LM,
    batch_size: int,
    propose_len: int,
    vocab_size: int,
    context_len: int,
    generator: torch.Generator,
):
    """Simulate one speculative decoding verification step for a batch.

    The draft samples ``propose_len`` tokens per sequence; the target verifies
    all of them in one forward pass.  A token is accepted when the draft and
    target argmax agree, and acceptance stops at the first mismatch (prefix
    rule), matching speculative decoding semantics.  Real engines use
    probabilistic rejection sampling; the data layout is identical.
    """
    states = []
    for sample_id in range(batch_size):
        context = torch.randint(0, vocab_size, (context_len,), generator=generator)
        start = context_len
        positions = torch.arange(start, start + propose_len)
        with torch.no_grad():
            # Toy autoregressive draft: propose K tokens one by one.
            proposed = []
            prev_token = context[-1]
            for i in range(propose_len):
                _, step_logits = draft(prev_token.view(1), (positions[i] - 1).view(1))
                next_token = step_logits.argmax(dim=-1)
                proposed.append(next_token)
                prev_token = next_token
            draft_tokens = torch.cat(proposed)
            target_h, target_logits = target(draft_tokens, positions)
            # Target distribution for token i comes from the previous position.
            _, prev_logits = target(context[-1].view(1), (positions[0] - 1).view(1))
            verify_logits = torch.cat([prev_logits, target_logits[:-1]], dim=0)

        target_choice = verify_logits.argmax(dim=-1)

        # Greedy verification: the draft token is accepted when it matches the
        # target's argmax; acceptance stops at the first mismatch.
        accepted = torch.zeros(propose_len, dtype=torch.bool)
        for i in range(propose_len):
            if draft_tokens[i].item() == target_choice[i].item():
                accepted[i] = True
            else:
                break

        states.append(
            RejectionState(
                token_ids=draft_tokens.detach().cpu(),
                positions=positions.detach().cpu(),
                accepted=accepted,
                hidden_states=target_h.detach().cpu(),
                target_logits=target_logits.detach().cpu(),
                sample_id=sample_id,
                step=0,
            )
        )
    return states


def run_training_loop(args, verbose: bool = True) -> dict:
    """Run the synthetic rejection-state distillation loop and return metrics."""
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target = _LM(args.vocab_size, args.hidden_dim)
    draft = _LM(args.vocab_size, args.hidden_dim)
    # Start the draft close to the target so that each verification step has a
    # non-trivial accepted prefix followed by rejected tokens.
    draft.load_state_dict(target.state_dict())
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)

    init_params = [p.detach().clone() for p in draft.parameters()]
    optimizer = torch.optim.Adam(draft.parameters(), lr=args.lr)

    if verbose:
        print("== Rejection-state distillation training loop ==")
        print(f"target: frozen toy LM | draft: trainable toy LM | vocab={args.vocab_size} hidden={args.hidden_dim}")

    last_states = None
    first_loss = last_loss = None
    first_accept = last_accept = None
    first_rejected = last_rejected = None
    total_tokens = args.batch_size * args.propose_len
    for it in range(1, args.steps + 1):
        draft.eval()
        states = propose_and_verify(
            draft, target, args.batch_size, args.propose_len, args.vocab_size, args.context_len, generator
        )
        batch = collate_states(states)
        rejected = batch["rejected_mask"]
        num_rejected = int(rejected.sum().item())
        num_accepted = int(batch["accepted"].sum().item())

        draft.train()
        draft_h, draft_logits = draft(batch["token_ids"], batch["positions"])
        scd = rejected_state_scd_loss(batch["hidden_states"], draft_h, rejected)
        if num_rejected > 0:
            kd = soft_target_distillation_loss(
                draft_logits[rejected], batch["target_logits"][rejected], labels=None, temperature=2.0
            )
            ncd = similarity_consistency_loss(draft_h[rejected], batch["hidden_states"][rejected])
            loss = scd + 0.5 * kd + 0.3 * ncd
        else:
            loss = scd

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        last_states = states
        last_loss = float(loss.item())
        last_accept = num_accepted / total_tokens
        last_rejected = num_rejected
        if it == 1:
            first_loss, first_accept, first_rejected = last_loss, last_accept, num_rejected
        if verbose and (it == 1 or it % 10 == 0 or it == args.steps):
            print(
                f"iter {it:3d} | rejected {num_rejected:3d}/{total_tokens:3d} "
                f"| loss {last_loss:.4f}"
            )

    # Persist one state so the checker script can audit it independently.
    out_path = out_dir / "state_last.pt"
    # Prefer a snapshot that contains both an accepted prefix and rejected
    # tokens so that the exported sample is informative for the checker.
    snapshot = next(
        (s for s in last_states if 0 < int(s.accepted.sum()) < s.accepted.numel()),
        last_states[0],
    )
    save_state(snapshot, str(out_path))

    delta = sum(float((p.detach() - p0).norm()) for p, p0 in zip(draft.parameters(), init_params))
    if verbose:
        print(f"draft parameter update L2 norm: {delta:.6f}")
        print(f"saved rejection state: {out_path}")
        print("next: python scripts/check_rejection_state.py", out_path)

    if delta <= 0:
        raise SystemExit("draft parameters were not updated")
    if not any(s.validate()["has_rejected"] for s in last_states):
        raise SystemExit("no rejected tokens were produced")

    return {
        "seed": args.seed,
        "steps": args.steps,
        "loss_first": first_loss,
        "loss_last": last_loss,
        "loss_reduction_pct": (1.0 - last_loss / first_loss) * 100.0 if first_loss else 0.0,
        "accept_rate_first": first_accept,
        "accept_rate_last": last_accept,
        "rejected_first": first_rejected,
        "rejected_last": last_rejected,
        "total_tokens_per_iter": total_tokens,
        "param_update_norm": delta,
        "state_path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic rejection-state distillation training loop.")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--context_len", type=int, default=8)
    parser.add_argument("--propose_len", type=int, default=6)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--vocab_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=str(Path(RESULTS_ROOT) / "rejection_state"))
    args = parser.parse_args()
    run_training_loop(args)


if __name__ == "__main__":
    main()
