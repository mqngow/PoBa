"""Train PoBa MaskablePPO agent across Phase A warm-up and Phase B self-play."""

import argparse
from pathlib import Path

from poba.config import CHECKPOINTS_DIR, LOGS_DIR, EnvConfig, PPOConfig
from poba.env import make_vec_poba_env
from poba.network import build_maskable_ppo, load_maskable_ppo
from poba.self_play import CurriculumStage, run_curriculum


def _build_stages(args: argparse.Namespace) -> list[CurriculumStage]:
    """Assemble the curriculum stage list requested via CLI flags."""
    if args.phase == "smoke":
        return [CurriculumStage("random", args.n_steps * args.n_envs)]
    if args.phase == "warmup":
        return [
            CurriculumStage("random", args.random_steps),
            CurriculumStage("max_power", args.max_power_steps),
            CurriculumStage("simple_heuristics", args.heuristic_steps),
        ]
    if args.phase == "selfplay":
        return [CurriculumStage("self_play", args.self_play_steps)]
    return [
        CurriculumStage("random", args.random_steps),
        CurriculumStage("max_power", args.max_power_steps),
        CurriculumStage("simple_heuristics", args.heuristic_steps),
        CurriculumStage("self_play", args.self_play_steps),
    ]


def main() -> None:
    """CLI entrypoint for training MaskablePPO on local Pokémon Showdown."""
    parser = argparse.ArgumentParser(description="Train PoBa MaskablePPO agent.")
    parser.add_argument(
        "--phase",
        choices=["all", "warmup", "selfplay", "smoke"],
        default="all",
        help="Training curriculum phase to execute.",
    )
    parser.add_argument("--run-name", type=str, default="poba_run", help="Run identifier.")
    parser.add_argument("--random-steps", type=int, default=100_000)
    parser.add_argument("--max-power-steps", type=int, default=250_000)
    parser.add_argument("--heuristic-steps", type=int, default=350_000)
    parser.add_argument("--self-play-steps", type=int, default=300_000)
    parser.add_argument("--save-freq", type=int, default=25_000)
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel Showdown worker environments (default 4).",
    )
    parser.add_argument(
        "--no-subproc",
        action="store_true",
        help="Use DummyVecEnv instead of SubprocVecEnv (useful for debugging).",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=512,
        help="Rollout steps per env before each PPO update (total batch = n_steps * n_envs).",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4, help="PPO epochs per rollout update.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Initial learning rate.")
    parser.add_argument("--min-lr", type=float, default=2e-5, help="Final LR for linear decay.")
    parser.add_argument(
        "--lr-schedule",
        choices=["linear", "constant"],
        default="linear",
        help="Learning rate schedule across each curriculum stage.",
    )
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-prob-tracker",
        action="store_true",
        help="Ablation mode: zero-fill unknown opponent moves and items.",
    )
    parser.add_argument(
        "--sparse-rewards",
        action="store_true",
        help="Ablation mode: use terminal +1/-1 win/loss rewards only.",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .zip to resume from.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device.")
    args = parser.parse_args()

    # Configure environment, ablation flags, and PPO hyperparameters
    env_cfg = EnvConfig(
        use_prob_tracker=not args.no_prob_tracker,
        shaped_rewards=not args.sparse_rewards,
    )
    ppo_cfg = PPOConfig(
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        lr_schedule=args.lr_schedule,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        ent_coef=args.ent_coef,
        seed=args.seed,
    )

    # Spawn parallel Showdown workers (each with its own OpponentPoolPlayer)
    env = make_vec_poba_env(
        n_envs=args.n_envs,
        env_config=env_cfg,
        seed=args.seed,
        use_subproc=not args.no_subproc,
    )

    ckpt_dir = CHECKPOINTS_DIR / args.run_name
    tb_dir = LOGS_DIR / "tensorboard"

    try:
        if args.resume is not None:
            model = load_maskable_ppo(
                args.resume, env=env, tensorboard_log=str(tb_dir), device=args.device
            )
        else:
            model = build_maskable_ppo(
                env,
                ppo_config=ppo_cfg,
                tensorboard_log=tb_dir,
                device=args.device,
                verbose=1,
            )

        stages = _build_stages(args)
        final_ckpt = run_curriculum(
            model=model,
            opponent_pool=None,
            stages=stages,
            checkpoint_dir=ckpt_dir,
            save_freq=args.save_freq,
            tb_log_name=args.run_name,
        )
        print(f"\nTraining complete. Final checkpoint: {final_ckpt}")
        print(f"TensorBoard logs: {tb_dir / args.run_name}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
