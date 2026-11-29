"""Run win-rate benchmarks and ablation suites against local Showdown baselines."""

import argparse
import asyncio
from pathlib import Path

from poba.config import RESULTS_DIR
from poba.evaluate import (
    plot_win_rates,
    run_ablation_suite,
    run_benchmark_suite,
    save_benchmark_results,
)


def _parse_extra_checkpoints(items: list[str]) -> dict[str, Path]:
    """Parse --vs-checkpoint NAME=PATH entries into a mapping."""
    parsed: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH for --vs-checkpoint, got {item!r}.")
        name, path_str = item.split("=", 1)
        parsed[name.strip()] = Path(path_str.strip())
    return parsed


def main() -> None:
    """CLI entrypoint for 1,000-battle benchmarks and ablation comparisons."""
    parser = argparse.ArgumentParser(description="Evaluate PoBa checkpoints and ablations.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Primary model .zip path.")
    parser.add_argument("--agent-name", type=str, default="poba_full", help="Primary label.")
    parser.add_argument("--n-battles", type=int, default=1000, help="Battles per matchup.")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent battles.")
    parser.add_argument(
        "--no-prob-tracker",
        action="store_true",
        help="Disable Smogon probability tracker on primary checkpoint.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions stochastically instead of deterministic argmax.",
    )
    parser.add_argument(
        "--vs-checkpoint",
        action="append",
        default=[],
        help="Extra checkpoint opponent formatted as NAME=PATH.",
    )
    parser.add_argument(
        "--ablation-no-prob",
        type=Path,
        default=None,
        help="Optional no-prob-tracker checkpoint .zip for side-by-side ablation.",
    )
    parser.add_argument(
        "--ablation-sparse",
        type=Path,
        default=None,
        help="Optional sparse-reward checkpoint .zip for side-by-side ablation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR / "eval",
        help="Directory for CSV, JSON, and PNG plots.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Inference device.")
    args = parser.parse_args()

    extra_ckpts = _parse_extra_checkpoints(args.vs_checkpoint)
    deterministic = not args.stochastic

    # Run multi-variant ablation comparison if any ablation checkpoint was supplied
    if args.ablation_no_prob is not None or args.ablation_sparse is not None:
        variants: dict[str, tuple[Path, bool]] = {
            args.agent_name: (args.checkpoint, not args.no_prob_tracker)
        }
        if args.ablation_no_prob is not None:
            variants["no_prob_tracker"] = (args.ablation_no_prob, False)
        if args.ablation_sparse is not None:
            variants["sparse_rewards"] = (args.ablation_sparse, True)

        results = asyncio.run(
            run_ablation_suite(
                variants,
                n_battles=args.n_battles,
                concurrency=args.concurrency,
                deterministic=deterministic,
                extra_checkpoints=extra_ckpts,
                device=args.device,
            )
        )
    else:
        results = asyncio.run(
            run_benchmark_suite(
                args.checkpoint,
                agent_name=args.agent_name,
                n_battles=args.n_battles,
                concurrency=args.concurrency,
                use_prob_tracker=not args.no_prob_tracker,
                deterministic=deterministic,
                extra_checkpoints=extra_ckpts,
                device=args.device,
            )
        )

    csv_path, json_path = save_benchmark_results(results, args.output_dir)
    plot_path = plot_win_rates(results, args.output_dir / "win_rates.png")

    print("\n=== Evaluation Summary ===")
    for r in results:
        print(
            f"{r.agent_name:<18} vs {r.opponent_name:<24} "
            f"{r.wins:>4}W / {r.losses:<4}L ({r.win_rate * 100:5.1f}%) "
            f"[{r.battles_per_sec:.2f} b/s]"
        )
    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved Plot: {plot_path}")


if __name__ == "__main__":
    main()
