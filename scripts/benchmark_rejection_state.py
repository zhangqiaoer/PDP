"""Reproducible benchmark for the rejection-state distillation components.

Measures, on synthetic tensors and CPU:

1. Training-loop metrics over multiple seeds: first/last distillation loss,
   loss reduction, acceptance rate before/after, rejected-token counts and the
   draft parameter update norm.
2. Validator robustness: how many deliberately corrupted states are rejected
   by ``RejectionState.validate()``.
3. Export / load / validate overhead per state (milliseconds).

Results are printed as a Markdown table and written to
``$PDP_RESULTS_ROOT/rejection_state/benchmark.json``.

Usage:
    python scripts/benchmark_rejection_state.py --seeds 5 --steps 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.paths import RESULTS_ROOT  # noqa: E402
from distill import RejectionState, load_state, save_state  # noqa: E402
from examples.rejection_state_distillation import run_training_loop  # noqa: E402


def _valid_state(k: int = 6, dim: int = 32, vocab: int = 64) -> RejectionState:
    return RejectionState(
        token_ids=torch.randint(0, vocab, (k,)),
        positions=torch.arange(8, 8 + k),
        accepted=torch.tensor([True, True] + [False] * (k - 2)),
        hidden_states=torch.randn(k, dim),
        target_logits=torch.randn(k, vocab),
        sample_id=0,
        step=0,
    )


def validator_robustness() -> dict:
    """Corrupt a valid state in several ways and count detections."""
    cases = {}

    s = _valid_state()
    s.token_ids = s.token_ids[:-1]
    cases["length_mismatch"] = s

    s = _valid_state()
    s.accepted = torch.tensor([True, False, True, False, False, False])
    cases["non_prefix_mask"] = s

    s = _valid_state()
    s.hidden_states[0, 0] = float("nan")
    cases["nan_hidden"] = s

    s = _valid_state()
    s.positions = torch.tensor([8, 9, 9, 11, 12, 13])
    cases["non_increasing_positions"] = s

    s = _valid_state()
    s.hidden_states = s.hidden_states[:-1]
    cases["hidden_shape_mismatch"] = s

    s = _valid_state()
    s.accepted = s.accepted.float()
    cases["wrong_mask_dtype"] = s

    detected = 0
    for name, state in cases.items():
        try:
            state.validate()
        except ValueError:
            detected += 1
    return {
        "cases": len(cases),
        "detected": detected,
        "detection_rate": detected / len(cases),
        "case_names": list(cases),
    }


def export_overhead(repeats: int = 200, tmp_dir: Path = None) -> dict:
    tmp_dir = tmp_dir or Path(RESULTS_ROOT) / "rejection_state"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / "overhead_tmp.pt"
    state = _valid_state()

    t0 = time.perf_counter()
    for _ in range(repeats):
        save_state(state, str(path))
    t_save = (time.perf_counter() - t0) / repeats * 1000.0

    t0 = time.perf_counter()
    for _ in range(repeats):
        loaded = load_state(str(path))
        loaded.validate()
    t_load_validate = (time.perf_counter() - t0) / repeats * 1000.0

    path.unlink(missing_ok=True)
    return {
        "repeats": repeats,
        "save_ms_per_state": t_save,
        "load_validate_ms_per_state": t_load_validate,
        "total_ms_per_state": t_save + t_load_validate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark rejection-state distillation components.")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--propose_len", type=int, default=6)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--vocab_size", type=int, default=64)
    parser.add_argument("--out_dir", type=str, default=str(Path(RESULTS_ROOT) / "rejection_state"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for seed in range(args.seeds):
        run_args = Namespace(
            steps=args.steps,
            batch_size=args.batch_size,
            context_len=8,
            propose_len=args.propose_len,
            hidden_dim=args.hidden_dim,
            vocab_size=args.vocab_size,
            lr=1e-2,
            seed=seed,
            out_dir=str(out_dir / f"seed_{seed}"),
        )
        runs.append(run_training_loop(run_args, verbose=False))

    def mean(key):
        return sum(r[key] for r in runs) / len(runs)

    robustness = validator_robustness()
    overhead = export_overhead(tmp_dir=out_dir)

    report = {
        "config": {
            "seeds": args.seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "propose_len": args.propose_len,
            "hidden_dim": args.hidden_dim,
            "vocab_size": args.vocab_size,
            "device": "cpu",
            "torch": torch.__version__,
        },
        "runs": runs,
        "aggregate": {
            "loss_first": mean("loss_first"),
            "loss_last": mean("loss_last"),
            "loss_reduction_pct": mean("loss_reduction_pct"),
            "accept_rate_first": mean("accept_rate_first"),
            "accept_rate_last": mean("accept_rate_last"),
            "param_update_norm": mean("param_update_norm"),
        },
        "validator_robustness": robustness,
        "export_overhead": overhead,
    }
    out_path = out_dir / "benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    agg = report["aggregate"]
    print("## Training loop (mean over seeds)")
    print("| metric | value |")
    print("|---|---|")
    print(f"| loss first -> last | {agg['loss_first']:.4f} -> {agg['loss_last']:.4f} |")
    print(f"| loss reduction | {agg['loss_reduction_pct']:.1f}% |")
    print(f"| accept rate first -> last | {agg['accept_rate_first']:.3f} -> {agg['accept_rate_last']:.3f} |")
    print(f"| draft param update L2 norm | {agg['param_update_norm']:.3f} |")
    print()
    print("## Validator robustness")
    print(f"corrupted cases detected: {robustness['detected']}/{robustness['cases']} "
          f"({robustness['detection_rate'] * 100:.0f}%)")
    print()
    print("## Export overhead (per state)")
    print(f"save: {overhead['save_ms_per_state']:.3f} ms | "
          f"load+validate: {overhead['load_validate_ms_per_state']:.3f} ms | "
          f"total: {overhead['total_ms_per_state']:.3f} ms")
    print(f"\nreport saved: {out_path}")


if __name__ == "__main__":
    main()
