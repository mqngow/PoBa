"""Tests for parallel VecEnv / SubprocVecEnv curriculum training and broadcasting."""

import socket
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from poba.action_mask import ACTION_SPACE_SIZE
from poba.config import RANDBATS_STATS_PATH, SHOWDOWN_HOST, SHOWDOWN_PORT, PPOConfig
from poba.env import PoBaSingleAgentEnv, make_vec_poba_env
from poba.network import build_maskable_ppo
from poba.observation import BattleObservationEncoder
from poba.self_play import CurriculumStage, OpponentPoolPlayer, run_curriculum


class _DummyWrappedSingleAgent(gym.Env):
    """Minimal stand-in for SingleAgentWrapper exposing .opponent and dict obs."""

    def __init__(self, obs_space: spaces.Dict, opponent: OpponentPoolPlayer) -> None:
        super().__init__()
        self.opponent = opponent
        self.observation_space = obs_space
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.opponent.reset_battles()
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        mask[6] = 1
        return {"observation": self.observation_space.sample(), "action_mask": mask}, {}

    def step(self, action: int):
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        mask[6] = 1
        return {"observation": self.observation_space.sample(), "action_mask": mask}, 0.0, True, False, {}


def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP connection succeeds on host:port."""
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def test_vec_env_broadcasts_opponent_and_checkpoints(tmp_path) -> None:
    """env_method should forward set_fixed_opponent and add_checkpoint through Monitor+ActionMasker."""
    encoder = BattleObservationEncoder(prob_tracker=None)
    pools = [OpponentPoolPlayer(encoder=encoder, seed=i) for i in range(2)]

    def _make(pool: OpponentPoolPlayer):
        singles_stub = SimpleNamespace(
            encoder=encoder,
            reward_calculator=SimpleNamespace(reset=lambda: None),
        )
        wrapped = _DummyWrappedSingleAgent(encoder.observation_space, pool)
        poba_env = PoBaSingleAgentEnv(wrapped, singles_stub)
        return Monitor(ActionMasker(poba_env, lambda e: e.action_masks()))

    vec_env = DummyVecEnv([lambda p=p: _make(p) for p in pools])
    vec_env.env_method("set_fixed_opponent", "max_power")
    assert all(p.fixed_opponent_name == "max_power" for p in pools)

    ckpt_path = tmp_path / "snap.zip"
    vec_env.env_method("add_checkpoint", str(ckpt_path))
    assert all(p.checkpoint_paths == [Path(ckpt_path)] for p in pools)
    vec_env.close()


def test_subproc_vec_env_parallel_training(tmp_path) -> None:
    """Verify 4 parallel SubprocVecEnv workers train cleanly through Phase A -> Phase B."""
    if not _is_port_open(SHOWDOWN_HOST, SHOWDOWN_PORT):
        pytest.skip("Local Showdown server not running on localhost:8000")
    if not RANDBATS_STATS_PATH.exists():
        pytest.skip("Cached randbats stats JSON missing; run scripts/fetch_smogon_stats.py.")

    vec_env = make_vec_poba_env(n_envs=4, seed=42, use_subproc=True)
    cfg = PPOConfig(n_steps=128, batch_size=64, n_epochs=2, seed=42)
    try:
        model = build_maskable_ppo(
            vec_env,
            ppo_config=cfg,
            features_dim=128,
            net_arch=[64, 64],
            verbose=0,
        )
        stages = [
            CurriculumStage("random", 512),
            CurriculumStage("self_play", 512),
        ]
        final_ckpt = run_curriculum(
            model=model,
            opponent_pool=None,
            stages=stages,
            checkpoint_dir=tmp_path / "ckpts",
            save_freq=512,
        )
        assert final_ckpt.exists()
        assert (tmp_path / "ckpts" / "stage_random.zip").exists()
        assert (tmp_path / "ckpts" / "selfplay_init.zip").exists()
    finally:
        vec_env.close()
