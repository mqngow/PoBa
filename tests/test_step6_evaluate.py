"""Step 6 unit and integration tests for evaluation, ablations, plots, and ladder safety."""

import asyncio
import csv
import importlib.util
import json
import os
import socket

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from sb3_contrib.common.wrappers import ActionMasker

from poba.action_mask import ACTION_SPACE_SIZE
from poba.config import (
    PROJECT_ROOT,
    RANDBATS_STATS_PATH,
    SHOWDOWN_HOST,
    SHOWDOWN_PORT,
    PPOConfig,
)
from poba.evaluate import (
    LadderGameRecord,
    MatchupResult,
    plot_elo_trajectory,
    plot_win_rates,
    run_benchmark_suite,
    save_benchmark_results,
    save_ladder_results,
)
from poba.network import build_maskable_ppo
from poba.observation import BattleObservationEncoder
from poba.prob_tracker import ProbTracker


class _DummyEvalEnv(gym.Env):
    """Minimal dummy env matching full ProbTracker observation spaces for checkpoint creation."""

    def __init__(self, obs_space: spaces.Dict) -> None:
        super().__init__()
        self.observation_space = obs_space
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action: int):
        return self.observation_space.sample(), 0.0, True, False, {}

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        mask[6] = True
        return mask


def _load_play_ladder_module():
    """Import scripts/play_ladder.py as a module without sys.path edits."""
    script_path = PROJECT_ROOT / "scripts" / "play_ladder.py"
    spec = importlib.util.spec_from_file_location("play_ladder", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP connection succeeds on host:port."""
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def test_save_benchmark_results_and_plot(tmp_path) -> None:
    """Verify CSV/JSON exports and grouped bar chart PNG creation for ablation benchmarks."""
    results = [
        MatchupResult("full", "RandomPlayer", 100, 95, 5, 0, 0.95, 5.0, 20.0),
        MatchupResult("full", "MaxBasePowerPlayer", 100, 80, 20, 0, 0.80, 6.0, 16.7),
        MatchupResult("full", "SimpleHeuristicsPlayer", 100, 60, 40, 0, 0.60, 7.0, 14.3),
        MatchupResult("no_prob_tracker", "RandomPlayer", 100, 90, 10, 0, 0.90, 5.0, 20.0),
        MatchupResult("no_prob_tracker", "MaxBasePowerPlayer", 100, 72, 28, 0, 0.72, 6.0, 16.7),
        MatchupResult("no_prob_tracker", "SimpleHeuristicsPlayer", 100, 52, 48, 0, 0.52, 7.0, 14.3),
        MatchupResult("sparse_rewards", "RandomPlayer", 100, 85, 15, 0, 0.85, 5.0, 20.0),
        MatchupResult("sparse_rewards", "MaxBasePowerPlayer", 100, 65, 35, 0, 0.65, 6.0, 16.7),
        MatchupResult("sparse_rewards", "SimpleHeuristicsPlayer", 100, 45, 55, 0, 0.45, 7.0, 14.3),
    ]

    csv_path, json_path = save_benchmark_results(results, tmp_path)
    png_path = plot_win_rates(results, tmp_path / "win_rates.png")

    with csv_path.open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    with json_path.open("r", encoding="utf-8") as f:
        json_rows = json.load(f)

    assert len(csv_rows) == 9
    assert len(json_rows) == 9
    assert png_path.exists() and png_path.stat().st_size > 0


def test_save_ladder_results_and_elo_plot(tmp_path) -> None:
    """Verify ladder summary JSON/CSV and ELO trajectory PNG generation."""
    records = [
        LadderGameRecord(
            game_idx=i,
            battle_tag=f"battle-gen9randombattle-{i}",
            opponent=f"bot_{i}",
            result="win" if i % 3 != 0 else "loss",
            rating_before=1000 + (i - 1) * 12,
            rating_after=1000 + i * 12,
            turns=15 + i,
        )
        for i in range(1, 11)
    ]

    csv_path, json_path = save_ladder_results(records, tmp_path)
    png_path = plot_elo_trajectory(records, tmp_path / "elo.png")

    with json_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    assert csv_path.exists()
    assert summary["n_games"] == 10
    assert summary["wins"] == 7
    assert summary["losses"] == 3
    assert summary["peak_elo"] == 1120
    assert summary["final_elo"] == 1120
    assert summary["win_rate"] == pytest.approx(0.7)
    assert png_path.exists() and png_path.stat().st_size > 0


def test_play_ladder_safety_guard_blocks_unregistered_bot() -> None:
    """Unregistered accounts must be blocked from queuing the public Showdown ladder."""
    validate_ladder_safety = _load_play_ladder_module().validate_ladder_safety

    with pytest.raises(ValueError, match="--bot-registered"):
        validate_ladder_safety(server="showdown", mode="ladder", bot_registered=False)

    # Registered bot, accept-challenges mode, and local server should all be permitted
    validate_ladder_safety(server="showdown", mode="ladder", bot_registered=True)
    validate_ladder_safety(server="showdown", mode="accept", bot_registered=False)
    validate_ladder_safety(server="local", mode="ladder", bot_registered=False)


def test_play_ladder_loads_dotenv(tmp_path, monkeypatch) -> None:
    """load_dotenv should load unset credentials from .env without overriding existing env vars."""
    load_dotenv = _load_play_ladder_module().load_dotenv
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# Bot credentials\nPS_USERNAME=MyBot\nPS_PASSWORD="secret_pass"\n',
        encoding="utf-8",
    )

    # Unset variables should be loaded from .env
    monkeypatch.delenv("PS_USERNAME", raising=False)
    monkeypatch.delenv("PS_PASSWORD", raising=False)
    load_dotenv(env_file)
    assert os.environ["PS_USERNAME"] == "MyBot"
    assert os.environ["PS_PASSWORD"] == "secret_pass"

    # Pre-existing environment variables must take precedence over .env
    monkeypatch.setenv("PS_USERNAME", "OverrideBot")
    load_dotenv(env_file)
    assert os.environ["PS_USERNAME"] == "OverrideBot"


def test_live_benchmark_suite_small(tmp_path) -> None:
    """Run a small 4-battle-per-opponent benchmark suite against local Showdown."""
    if not _is_port_open(SHOWDOWN_HOST, SHOWDOWN_PORT):
        pytest.skip("Local Showdown server not running on localhost:8000")
    if not RANDBATS_STATS_PATH.exists():
        pytest.skip("Cached randbats stats JSON missing; run scripts/fetch_smogon_stats.py.")

    encoder = BattleObservationEncoder(ProbTracker.from_file(enabled=True))
    dummy = ActionMasker(_DummyEvalEnv(encoder.observation_space), lambda e: e.action_masks())
    model = build_maskable_ppo(
        dummy,
        ppo_config=PPOConfig(n_steps=16, batch_size=8, n_epochs=1),
        features_dim=64,
        net_arch=[32],
        device="cpu",
        verbose=0,
    )
    ckpt = tmp_path / "eval_agent.zip"
    model.save(ckpt)

    results = asyncio.run(run_benchmark_suite(ckpt, n_battles=4, concurrency=2))
    assert [r.opponent_name for r in results] == [
        "RandomPlayer",
        "MaxBasePowerPlayer",
        "SimpleHeuristicsPlayer",
    ]
    for r in results:
        assert r.n_battles == 4
        assert r.wins + r.losses + r.ties == 4

    csv_path, json_path = save_benchmark_results(results, tmp_path)
    png_path = plot_win_rates(results, tmp_path / "live_win_rates.png")
    assert csv_path.exists() and json_path.exists()
    assert png_path.exists() and png_path.stat().st_size > 0
