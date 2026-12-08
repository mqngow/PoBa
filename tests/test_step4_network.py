"""Step 4 unit and integration tests for PoBaFeaturesExtractor and MaskablePPO."""

import socket

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from poke_env.player import RandomPlayer
from sb3_contrib.common.wrappers import ActionMasker

from poba.action_mask import ACTION_SPACE_SIZE
from poba.config import (
    BATTLE_FORMAT,
    RANDBATS_STATS_PATH,
    SHOWDOWN_HOST,
    SHOWDOWN_PORT,
    PPOConfig,
    get_local_server_config,
)
from poba.env import make_poba_env
from poba.network import (
    LinearLRSchedule,
    PoBaFeaturesExtractor,
    build_maskable_ppo,
    load_maskable_ppo,
)
from poba.observation import BattleObservationEncoder
from poba.prob_tracker import ProbTracker


class _DummyBattleEnv(gym.Env):
    """Lightweight Gymnasium environment matching PoBa's observation and action spaces."""

    def __init__(self, obs_space: spaces.Dict, legal_action: int = 6, seed: int = 0) -> None:
        super().__init__()
        self.observation_space = obs_space
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)
        self._legal_action = legal_action
        self._step_count = 0
        self.observation_space.seed(seed)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._step_count = 0
        return self.observation_space.sample(), {}

    def step(self, action: int):
        self._step_count += 1
        terminated = self._step_count >= 8
        reward = 1.0 if terminated else 0.0
        return self.observation_space.sample(), reward, terminated, False, {}

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        mask[self._legal_action] = True
        return mask


def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP connection succeeds on host:port."""
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def test_features_extractor_shapes_and_gradients() -> None:
    """Verify forward output shape, finite activations, and embedding gradient flow."""
    encoder = BattleObservationEncoder(prob_tracker=None)
    extractor = PoBaFeaturesExtractor(encoder.observation_space, features_dim=128)

    # Include padding index 0 in slot 0 and non-zero IDs in slot 1 to verify padding_idx=0
    obs = {
        "species_ids": th.tensor([[0, 5], [2, 10], [0, 3], [7, 1]], dtype=th.int64),
        "move_ids": th.tensor([[0, 4, 8, 12]] * 4, dtype=th.int64),
        "move_types": th.tensor([[0, 1, 2, 3]] * 4, dtype=th.int64),
        "continuous": th.randn(4, encoder.continuous_dim, dtype=th.float32),
    }

    out = extractor(obs)
    assert out.shape == (4, 128)
    assert th.isfinite(out).all()

    # Backpropagate and confirm gradients flow to non-padding embeddings and MLP weights
    out.sum().backward()
    assert extractor.species_emb.weight.grad is not None
    assert th.all(extractor.species_emb.weight.grad[0] == 0)
    assert extractor.species_emb.weight.grad[1:].abs().sum() > 0
    assert extractor.mlp[0].weight.grad is not None


def test_prob_bottleneck_and_linear_lr_schedule() -> None:
    """Verify dedicated ProbTracker bottleneck branch and linear LR decay math."""
    sample_stats = {
        "Charizard": {
            "roles": {
                "Attacker": {
                    "weight": 1.0,
                    "abilities": {"Blaze": 1.0},
                    "items": {"Heavy-Duty Boots": 1.0},
                    "moves": {"Flamethrower": 1.0, "Hurricane": 1.0},
                }
            }
        }
    }
    encoder = BattleObservationEncoder(ProbTracker(sample_stats, enabled=True))
    extractor = PoBaFeaturesExtractor(encoder.observation_space, features_dim=128, prob_emb_dim=32)
    assert extractor.prob_encoder is not None

    obs = {
        "species_ids": th.tensor([[1, 2], [3, 4]], dtype=th.int64),
        "move_ids": th.tensor([[1, 2, 3, 4]] * 2, dtype=th.int64),
        "move_types": th.tensor([[1, 2, 3, 4]] * 2, dtype=th.int64),
        "continuous": th.randn(2, encoder.continuous_dim, dtype=th.float32),
        "prob_features": th.rand(2, encoder.prob_dim, dtype=th.float32),
    }
    out = extractor(obs)
    assert out.shape == (2, 128)
    out.sum().backward()
    assert extractor.prob_encoder[0].weight.grad is not None

    sched = LinearLRSchedule(initial_lr=2e-4, min_lr=2e-5)
    assert sched(1.0) == pytest.approx(2e-4)
    assert sched(0.5) == pytest.approx(1.1e-4)
    assert sched(0.0) == pytest.approx(2e-5)


def test_maskable_ppo_save_load_and_tb_logging(tmp_path) -> None:
    """Verify MaskablePPO training, TensorBoard logging, checkpoint save/load, and masking."""
    encoder = BattleObservationEncoder(prob_tracker=None)
    dummy = ActionMasker(_DummyBattleEnv(encoder.observation_space, legal_action=7), lambda e: e.action_masks())
    tb_dir = tmp_path / "tb"

    cfg = PPOConfig(n_steps=32, batch_size=16, n_epochs=1, seed=7)
    model = build_maskable_ppo(
        dummy,
        ppo_config=cfg,
        tensorboard_log=tb_dir,
        features_dim=64,
        net_arch=[64, 64],
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=64, tb_log_name="unit_smoke")

    # Verify TensorBoard event files were generated
    tb_events = list(tb_dir.rglob("events.out.tfevents.*"))
    assert len(tb_events) >= 1

    # Save and reload without custom_objects, then verify identical masked prediction
    ckpt_path = tmp_path / "model.zip"
    model.save(ckpt_path)
    loaded = load_maskable_ppo(ckpt_path, device="cpu")

    obs, _ = dummy.reset()
    mask = dummy.action_masks()
    act_orig, _ = model.predict(obs, action_masks=mask, deterministic=True)
    act_load, _ = loaded.predict(obs, action_masks=mask, deterministic=True)
    assert int(act_orig) == 7
    assert int(act_load) == 7


def test_live_smoke_training_2048_steps(tmp_path) -> None:
    """Run a 2,048-step MaskablePPO smoke training run against local Showdown."""
    if not _is_port_open(SHOWDOWN_HOST, SHOWDOWN_PORT):
        pytest.skip("Local Showdown server not running on localhost:8000")
    if not RANDBATS_STATS_PATH.exists():
        pytest.skip("Cached randbats stats JSON missing; run scripts/fetch_smogon_stats.py.")

    opponent = RandomPlayer(
        battle_format=BATTLE_FORMAT,
        server_configuration=get_local_server_config(),
    )
    env = make_poba_env(opponent=opponent)
    tb_dir = tmp_path / "tb"
    cfg = PPOConfig(n_steps=512, batch_size=64, n_epochs=2, seed=42)

    try:
        model = build_maskable_ppo(env, ppo_config=cfg, tensorboard_log=tb_dir, verbose=0)
        model.learn(total_timesteps=2048, tb_log_name="live_smoke")

        ckpt_path = tmp_path / "live_smoke.zip"
        model.save(ckpt_path)
        assert ckpt_path.exists()
        assert len(list(tb_dir.rglob("events.out.tfevents.*"))) >= 1

        loaded = load_maskable_ppo(ckpt_path, device="cpu")
        obs, _ = env.reset()
        mask = env.action_masks()
        action, _ = loaded.predict(obs, action_masks=mask, deterministic=True)
        assert mask[int(action)]
    finally:
        env.close()
