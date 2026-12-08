"""Step 5 unit tests for CheckpointOpponent, OpponentPoolPlayer, and curriculum runner."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from poke_env.battle import Move, PokemonType
from poke_env.player import Player
from sb3_contrib.common.wrappers import ActionMasker

from poba.action_mask import ACTION_SPACE_SIZE
from poba.config import PPOConfig
from poba.network import build_maskable_ppo
from poba.observation import BattleObservationEncoder
from poba.self_play import (
    CheckpointOpponent,
    CurriculumStage,
    OpponentPoolPlayer,
    run_curriculum,
)


class _DummySelfPlayEnv(gym.Env):
    """Minimal environment matching PoBa spaces for fast offline curriculum tests."""

    def __init__(self, obs_space: spaces.Dict, opponent_pool: OpponentPoolPlayer) -> None:
        super().__init__()
        self.observation_space = obs_space
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)
        self._pool = opponent_pool
        self._steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._steps = 0
        self._pool.reset_battles()
        return self.observation_space.sample(), {}

    def step(self, action: int):
        self._steps += 1
        terminated = self._steps >= 8
        return self.observation_space.sample(), float(terminated), terminated, False, {}

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        mask[6] = True
        return mask


def test_checkpoint_opponent_predicts_legal_order(tmp_path) -> None:
    """CheckpointOpponent should load saved weights and obey the single legal action mask."""
    encoder = BattleObservationEncoder(prob_tracker=None)
    pool = OpponentPoolPlayer(encoder=encoder)
    env = ActionMasker(_DummySelfPlayEnv(encoder.observation_space, pool), lambda e: e.action_masks())
    model = build_maskable_ppo(
        env, ppo_config=PPOConfig(n_steps=16, batch_size=8, n_epochs=1), features_dim=64, net_arch=[32], device="cpu", verbose=0
    )
    ckpt = tmp_path / "ckpt.zip"
    model.save(ckpt)

    opp = CheckpointOpponent(ckpt, encoder=encoder, deterministic=True, device="cpu")
    move0 = Move("flamethrower", gen=9)
    lead = SimpleNamespace(
        species="Charizard",
        base_species="charizard",
        current_hp_fraction=1.0,
        fainted=False,
        active=True,
        status=None,
        types=[PokemonType.FIRE, PokemonType.FLYING],
        base_stats={"hp": 78, "atk": 84, "def": 78, "spa": 109, "spd": 85, "spe": 100},
        boosts={"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0},
        is_terastallized=False,
        moves={"flamethrower": move0},
        available_z_moves=[],
        item=None,
        ability=None,
        damage_multiplier=lambda _m: 1.0,
    )
    expected_order = Player.create_order(move0)
    battle = SimpleNamespace(
        gen=9,
        player_username="p2",
        battle_tag="test-battle",
        logger=None,
        team={"p2: Charizard": lead},
        opponent_team={},
        active_pokemon=lead,
        opponent_active_pokemon=None,
        available_moves=[move0],
        available_switches=[],
        trapped=False,
        can_mega_evolve=False,
        can_z_move=False,
        can_dynamax=False,
        can_tera=False,
        used_tera=False,
        opponent_used_tera=False,
        force_switch=False,
        wait=False,
        _wait=False,
        finished=False,
        weather={},
        fields={},
        side_conditions={},
        opponent_side_conditions={},
        turn=1,
        valid_orders=[expected_order],
    )

    chosen = opp.choose_move(battle)
    assert str(chosen) == str(expected_order)


def test_opponent_pool_sampling_and_phase_transitions(tmp_path) -> None:
    """Verify Phase A fixed opponents, bounded pool size, and ~80/20 Phase B sampling."""
    encoder = BattleObservationEncoder(prob_tracker=None)
    pool = OpponentPoolPlayer(encoder=encoder, checkpoint_prob=0.8, max_pool_size=3, seed=123)

    # Phase A fixed opponent transitions
    for name in ("random", "max_power", "simple_heuristics"):
        pool.set_fixed_opponent(name)
        pool.reset_battles()
        assert pool.last_opponent_label == f"heuristic:{name}"

    # Verify bounded pool pruning keeps only the newest max_pool_size checkpoints
    dummy_env = ActionMasker(
        _DummySelfPlayEnv(encoder.observation_space, pool), lambda e: e.action_masks()
    )
    model = build_maskable_ppo(
        dummy_env,
        ppo_config=PPOConfig(n_steps=16, batch_size=8, n_epochs=1),
        features_dim=64,
        net_arch=[32],
        device="cpu",
        verbose=0,
    )
    for idx in range(5):
        p = tmp_path / f"ckpt_{idx}.zip"
        model.save(p)
        pool.add_checkpoint(p)
    assert len(pool.checkpoint_paths) == 3
    assert [p.name for p in pool.checkpoint_paths] == ["ckpt_2.zip", "ckpt_3.zip", "ckpt_4.zip"]

    # Phase B mixed sampling (~80% checkpoints, ~20% heuristics)
    pool.set_fixed_opponent(None)
    ckpt_draws = 0
    for _ in range(200):
        pool.reset_battles()
        if pool.last_opponent_label.startswith("checkpoint:"):
            ckpt_draws += 1
    assert 0.65 <= ckpt_draws / 200 <= 0.95


def test_self_play_callback_and_curriculum_runner(tmp_path) -> None:
    """Verify run_curriculum saves stage checkpoints, periodic snapshots, and final_model.zip."""
    encoder = BattleObservationEncoder(prob_tracker=None)
    pool = OpponentPoolPlayer(encoder=encoder, checkpoint_prob=0.8, seed=7, device="cpu")
    env = ActionMasker(_DummySelfPlayEnv(encoder.observation_space, pool), lambda e: e.action_masks())
    model = build_maskable_ppo(
        env,
        ppo_config=PPOConfig(n_steps=16, batch_size=8, n_epochs=1),
        features_dim=64,
        net_arch=[32],
        device="cpu",
        verbose=0,
    )

    stages = [
        CurriculumStage("random", 32),
        CurriculumStage("max_power", 32),
        CurriculumStage("self_play", 64),
    ]
    ckpt_dir = tmp_path / "ckpts"
    final_path = run_curriculum(
        model=model,
        opponent_pool=pool,
        stages=stages,
        checkpoint_dir=ckpt_dir,
        save_freq=32,
    )

    assert (ckpt_dir / "stage_random.zip").exists()
    assert (ckpt_dir / "stage_max_power.zip").exists()
    assert (ckpt_dir / "selfplay_init.zip").exists()
    assert final_path == ckpt_dir / "final_model.zip"
    assert final_path.exists()
    # selfplay_init.zip plus at least one periodic snapshot from SelfPlayCallback
    assert len(pool.checkpoint_paths) >= 2


def test_run_curriculum_saves_interrupted_checkpoint(tmp_path, monkeypatch) -> None:
    """Pressing Ctrl+C (KeyboardInterrupt) mid-stage should save interrupted.zip cleanly."""
    encoder = BattleObservationEncoder(prob_tracker=None)
    pool = OpponentPoolPlayer(encoder=encoder, seed=7, device="cpu")
    env = ActionMasker(_DummySelfPlayEnv(encoder.observation_space, pool), lambda e: e.action_masks())
    model = build_maskable_ppo(
        env,
        ppo_config=PPOConfig(n_steps=16, batch_size=8, n_epochs=1),
        features_dim=64,
        net_arch=[32],
        device="cpu",
        verbose=0,
    )

    def _raise_interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(model, "learn", _raise_interrupt)
    ckpt_dir = tmp_path / "paused_ckpts"
    saved = run_curriculum(
        model=model,
        opponent_pool=pool,
        stages=[CurriculumStage("random", 100)],
        checkpoint_dir=ckpt_dir,
    )
    assert saved == ckpt_dir / "interrupted.zip"
    assert saved.exists()
