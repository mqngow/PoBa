"""Win-rate benchmarking, ablation test suites, and live Showdown ladder evaluation."""

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

# Force non-interactive backend so plotting works cleanly in headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import (
    MaxBasePowerPlayer,
    Player,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)

from poba.config import BATTLE_FORMAT, get_local_server_config
from poba.observation import BattleObservationEncoder
from poba.prob_tracker import ProbTracker
from poba.self_play import CheckpointOpponent


@dataclass(frozen=True)
class MatchupResult:
    """Aggregated win-rate and throughput metrics for one agent vs opponent matchup."""

    agent_name: str
    opponent_name: str
    n_battles: int
    wins: int
    losses: int
    ties: int
    win_rate: float
    elapsed_sec: float
    battles_per_sec: float


@dataclass(frozen=True)
class LadderGameRecord:
    """Per-game record extracted from live or local Showdown ladder play."""

    game_idx: int
    battle_tag: str
    opponent: str
    result: str
    rating_before: int | None
    rating_after: int | None
    turns: int


def build_eval_player(
    checkpoint: Path,
    *,
    use_prob_tracker: bool = True,
    deterministic: bool = True,
    device: str = "cpu",
    battle_format: str = BATTLE_FORMAT,
    server_configuration: ServerConfiguration | None = None,
    account_configuration: AccountConfiguration | None = None,
    max_concurrent_battles: int = 10,
    start_listening: bool = True,
) -> CheckpointOpponent:
    """Instantiate a CheckpointOpponent ready for local or live Showdown battles."""
    tracker = ProbTracker.from_file(enabled=use_prob_tracker)
    encoder = BattleObservationEncoder(prob_tracker=tracker)
    return CheckpointOpponent(
        checkpoint,
        encoder=encoder,
        deterministic=deterministic,
        device=device,
        battle_format=battle_format,
        server_configuration=server_configuration or get_local_server_config(),
        account_configuration=account_configuration,
        max_concurrent_battles=max_concurrent_battles,
        start_listening=start_listening,
    )


async def evaluate_matchup(
    agent: Player,
    opponent: Player,
    *,
    opponent_name: str,
    agent_name: str = "poba",
    n_battles: int = 1000,
) -> MatchupResult:
    """Run n_battles between agent and opponent and return MatchupResult metrics."""
    agent.reset_battles()
    opponent.reset_battles()

    start_time = time.perf_counter()
    await agent.battle_against(opponent, n_battles=n_battles)
    elapsed = time.perf_counter() - start_time

    wins = agent.n_won_battles
    losses = agent.n_lost_battles
    ties = agent.n_tied_battles
    finished = agent.n_finished_battles

    return MatchupResult(
        agent_name=agent_name,
        opponent_name=opponent_name,
        n_battles=finished,
        wins=wins,
        losses=losses,
        ties=ties,
        win_rate=(wins / finished) if finished > 0 else 0.0,
        elapsed_sec=elapsed,
        battles_per_sec=(finished / elapsed) if elapsed > 0 else 0.0,
    )


async def run_benchmark_suite(
    checkpoint: Path,
    *,
    agent_name: str = "poba",
    n_battles: int = 1000,
    concurrency: int = 10,
    use_prob_tracker: bool = True,
    deterministic: bool = True,
    extra_checkpoints: dict[str, Path] | None = None,
    server_configuration: ServerConfiguration | None = None,
    device: str = "cpu",
) -> list[MatchupResult]:
    """Evaluate a checkpoint against baseline bots and optional earlier checkpoints."""
    srv = server_configuration or get_local_server_config()
    agent = build_eval_player(
        checkpoint,
        use_prob_tracker=use_prob_tracker,
        deterministic=deterministic,
        device=device,
        server_configuration=srv,
        max_concurrent_battles=concurrency,
        start_listening=True,
    )

    opponents: list[tuple[str, Player]] = [
        (
            "RandomPlayer",
            RandomPlayer(
                battle_format=BATTLE_FORMAT,
                server_configuration=srv,
                max_concurrent_battles=concurrency,
            ),
        ),
        (
            "MaxBasePowerPlayer",
            MaxBasePowerPlayer(
                battle_format=BATTLE_FORMAT,
                server_configuration=srv,
                max_concurrent_battles=concurrency,
            ),
        ),
        (
            "SimpleHeuristicsPlayer",
            SimpleHeuristicsPlayer(
                battle_format=BATTLE_FORMAT,
                server_configuration=srv,
                max_concurrent_battles=concurrency,
            ),
        ),
    ]

    # Add earlier self-play checkpoints if requested
    for opp_name, opp_ckpt in (extra_checkpoints or {}).items():
        opponents.append(
            (
                opp_name,
                build_eval_player(
                    opp_ckpt,
                    use_prob_tracker=True,
                    deterministic=deterministic,
                    device=device,
                    server_configuration=srv,
                    max_concurrent_battles=concurrency,
                    start_listening=True,
                ),
            )
        )

    results: list[MatchupResult] = []
    for opp_name, opp_player in opponents:
        res = await evaluate_matchup(
            agent,
            opp_player,
            opponent_name=opp_name,
            agent_name=agent_name,
            n_battles=n_battles,
        )
        results.append(res)
    return results


async def run_ablation_suite(
    variants: dict[str, tuple[Path, bool]],
    *,
    n_battles: int = 1000,
    concurrency: int = 10,
    deterministic: bool = True,
    extra_checkpoints: dict[str, Path] | None = None,
    server_configuration: ServerConfiguration | None = None,
    device: str = "cpu",
) -> list[MatchupResult]:
    """Run benchmark suites across multiple ablation variants (variant -> (ckpt, use_prob))."""
    all_results: list[MatchupResult] = []
    for variant_name, (ckpt_path, use_prob) in variants.items():
        variant_results = await run_benchmark_suite(
            ckpt_path,
            agent_name=variant_name,
            n_battles=n_battles,
            concurrency=concurrency,
            use_prob_tracker=use_prob,
            deterministic=deterministic,
            extra_checkpoints=extra_checkpoints,
            server_configuration=server_configuration,
            device=device,
        )
        all_results.extend(variant_results)
    return all_results


def extract_ladder_records(player: Player) -> list[LadderGameRecord]:
    """Extract chronological per-game outcomes and ELO ratings from player.battles."""
    records: list[LadderGameRecord] = []
    for idx, battle in enumerate(player.battles.values(), start=1):
        if battle.won:
            result = "win"
        elif battle.lost:
            result = "loss"
        else:
            result = "tie"
        records.append(
            LadderGameRecord(
                game_idx=idx,
                battle_tag=battle.battle_tag,
                opponent=battle.opponent_username or "unknown",
                result=result,
                rating_before=battle.rating_before,
                rating_after=battle.rating,
                turns=battle.turn,
            )
        )
    return records


def save_benchmark_results(
    results: list[MatchupResult],
    output_dir: Path,
    prefix: str = "benchmark",
) -> tuple[Path, Path]:
    """Persist benchmark MatchupResults to CSV and JSON files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}.csv"
    json_path = output_dir / f"{prefix}.json"
    rows = [asdict(r) for r in results]

    fieldnames = list(MatchupResult.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    return csv_path, json_path


def save_ladder_results(
    records: list[LadderGameRecord],
    output_dir: Path,
    prefix: str = "ladder",
) -> tuple[Path, Path]:
    """Persist ladder game records and summary statistics to CSV and JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}.csv"
    json_path = output_dir / f"{prefix}.json"
    rows = [asdict(r) for r in records]

    fieldnames = list(LadderGameRecord.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_games = len(records)
    wins = sum(1 for r in records if r.result == "win")
    losses = sum(1 for r in records if r.result == "loss")
    ties = sum(1 for r in records if r.result == "tie")
    elos = [r.rating_after for r in records if r.rating_after is not None]

    summary = {
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": (wins / n_games) if n_games > 0 else 0.0,
        "peak_elo": max(elos) if elos else None,
        "final_elo": elos[-1] if elos else None,
        "games": rows,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return csv_path, json_path


def plot_win_rates(
    results: list[MatchupResult],
    output_path: Path,
    title: str = "PoBa Win-Rate Benchmarks",
) -> Path:
    """Plot a grouped bar chart comparing agent variants across opponent baselines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    opponents = list(dict.fromkeys(r.opponent_name for r in results))
    agents = list(dict.fromkeys(r.agent_name for r in results))
    lookup = {(r.agent_name, r.opponent_name): r.win_rate * 100.0 for r in results}

    fig, ax = plt.subplots(figsize=(max(7.0, 2.2 * len(opponents)), 5.0))
    n_agents = max(len(agents), 1)
    width = 0.75 / n_agents
    x_positions = list(range(len(opponents)))

    for idx, agent_name in enumerate(agents):
        offsets = [x + (idx - (n_agents - 1) / 2) * width for x in x_positions]
        heights = [lookup.get((agent_name, opp), 0.0) for opp in opponents]
        bars = ax.bar(offsets, heights, width=width, label=agent_name)
        for bar, val in zip(bars, heights, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.axhline(50.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(opponents)
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("Win Rate (%)")
    ax.set_title(title)
    if len(agents) > 1:
        ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_elo_trajectory(
    records: list[LadderGameRecord],
    output_path: Path,
    title: str = "Live Showdown Ladder ELO",
) -> Path:
    """Plot ELO progression across ladder games (or cumulative win rate if unrated)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.5))

    rated = [(r.game_idx, r.rating_after) for r in records if r.rating_after is not None]
    if rated:
        xs, ys = zip(*rated, strict=True)
        ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4, label="ELO")
        peak_idx = max(rated, key=lambda p: p[1])
        ax.scatter([peak_idx[0]], [peak_idx[1]], color="tab:orange", zorder=5, label=f"Peak ({peak_idx[1]})")
        ax.set_ylabel("ELO Rating")
    else:
        # Fallback if server/local test did not report numeric ratings
        xs = [r.game_idx for r in records]
        cum_wins = 0
        ys = []
        for idx, rec in enumerate(records, start=1):
            if rec.result == "win":
                cum_wins += 1
            ys.append(100.0 * cum_wins / idx)
        ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4, label="Cumulative Win Rate")
        ax.set_ylabel("Cumulative Win Rate (%)")
        ax.set_ylim(0.0, 105.0)

    ax.set_xlabel("Game #")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    if records:
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
