"""Run a trained PoBa checkpoint on Pokémon Showdown's bot-opted ladder or local server."""

import argparse
import asyncio
import os
from pathlib import Path

from poke_env import AccountConfiguration, ShowdownServerConfiguration

from poba.config import (
    BATTLE_FORMAT,
    PROJECT_ROOT,
    RESULTS_DIR,
    get_local_server_config,
)
from poba.evaluate import (
    build_eval_player,
    extract_ladder_records,
    plot_elo_trajectory,
    save_ladder_results,
)


def load_dotenv(env_path: Path = PROJECT_ROOT / ".env") -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)


def validate_ladder_safety(*, server: str, mode: str, bot_registered: bool) -> None:
    """Prevent queuing public ladder games without explicit bot registration."""
    if server == "showdown" and mode == "ladder" and not bot_registered:
        raise ValueError(
            "Refusing to queue on public Showdown ladder without --bot-registered. "
            "Pokémon Showdown requires bot accounts to be registered via /helpticket "
            "(/setbot) so they only match other bots and /allowbots opt-in players. "
            "Pass --bot-registered once registered, or test with --server local / --mode accept."
        )


async def _run_ladder_session(args: argparse.Namespace) -> None:
    """Connect to Showdown, opt into bot matchmaking, play games, and save ELO logs."""
    server_cfg = (
        ShowdownServerConfiguration if args.server == "showdown" else get_local_server_config()
    )
    account_cfg = (
        AccountConfiguration(args.username, args.password) if args.username else None
    )

    player = build_eval_player(
        args.checkpoint,
        use_prob_tracker=not args.no_prob_tracker,
        deterministic=not args.stochastic,
        device=args.device,
        battle_format=args.format,
        server_configuration=server_cfg,
        account_configuration=account_cfg,
        max_concurrent_battles=args.concurrency,
        start_listening=True,
    )

    # Wait for login and explicitly send /allowbots so Showdown enables bot matchmaking
    await player.ps_client.wait_for_login()
    await player.ps_client.send_message("/allowbots")

    if args.mode == "ladder":
        print(f"Queuing {args.n_games} {args.format} ladder games (concurrency={args.concurrency})...")
        await player.ladder(args.n_games)
    else:
        print(f"Waiting to accept {args.n_games} {args.format} challenges...")
        await player.accept_challenges(None, args.n_games)

    records = extract_ladder_records(player)
    csv_path, json_path = save_ladder_results(records, args.output_dir)
    plot_path = plot_elo_trajectory(records, args.output_dir / "elo_trajectory.png")

    elos = [r.rating_after for r in records if r.rating_after is not None]
    wins = sum(1 for r in records if r.result == "win")
    print("\n=== Ladder Session Summary ===")
    print(f"Games Played: {len(records)} | Wins: {wins} ({(wins / len(records) * 100) if records else 0:.1f}%)")
    if elos:
        print(f"Peak ELO    : {max(elos)} | Final ELO: {elos[-1]}")
    print(f"Saved CSV   : {csv_path}")
    print(f"Saved JSON  : {json_path}")
    print(f"Saved Plot  : {plot_path}")


def main() -> None:
    """CLI entrypoint defaulting to a small 10-game bot-safe test batch."""
    # Populate PS_USERNAME / PS_PASSWORD from repo-root .env before reading defaults
    load_dotenv()
    parser = argparse.ArgumentParser(description="Play PoBa on Showdown bot ladder.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained model .zip path.")
    parser.add_argument(
        "--n-games",
        type=int,
        default=10,
        help="Games to play (defaults to 10-game test batch; raise to 50+ once verified).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Concurrent games (default 1 for safe sequential public ladder queueing).",
    )
    parser.add_argument("--mode", choices=["ladder", "accept"], default="ladder")
    parser.add_argument("--server", choices=["showdown", "local"], default="showdown")
    parser.add_argument("--username", type=str, default=os.getenv("PS_USERNAME"))
    parser.add_argument("--password", type=str, default=os.getenv("PS_PASSWORD"))
    parser.add_argument(
        "--bot-registered",
        action="store_true",
        help="Confirm the Showdown account has the server bot flag (/setbot).",
    )
    parser.add_argument("--no-prob-tracker", action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--format", type=str, default=BATTLE_FORMAT)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "ladder")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    validate_ladder_safety(
        server=args.server, mode=args.mode, bot_registered=args.bot_registered
    )
    if args.server == "showdown" and (not args.username or not args.password):
        parser.error("--username and --password (or PS_USERNAME / PS_PASSWORD) are required for showdown.")
    if args.server == "showdown" and args.concurrency > 2:
        print(
            f"Warning: concurrency={args.concurrency} on public Showdown may trigger rate limits; "
            "concurrency=1 is recommended."
        )

    asyncio.run(_run_ladder_session(args))


if __name__ == "__main__":
    main()
