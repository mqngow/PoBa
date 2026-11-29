"""Custom PyTorch feature extractor and MaskablePPO builder for PoBa."""

import io
import zipfile
from contextlib import contextmanager
from pathlib import Path

import torch as th
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from poba.config import PPOConfig


class PoBaFeaturesExtractor(BaseFeaturesExtractor):
    """Combines learned embeddings for Pokémon/move IDs with continuous state features."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        features_dim: int = 256,
        species_emb_dim: int = 32,
        move_emb_dim: int = 16,
        type_emb_dim: int = 8,
    ) -> None:
        super().__init__(observation_space, features_dim=features_dim)

        # Infer vocabulary sizes directly from the integer Box upper bounds
        self.num_species = int(observation_space["species_ids"].high[0]) + 1
        self.num_moves = int(observation_space["move_ids"].high[0]) + 1
        self.num_types = int(observation_space["move_types"].high[0]) + 1
        continuous_dim = int(observation_space["continuous"].shape[0])

        # Reserve index 0 as a zeroed padding embedding for unknown/empty slots
        self.species_emb = nn.Embedding(self.num_species, species_emb_dim, padding_idx=0)
        self.move_emb = nn.Embedding(self.num_moves, move_emb_dim, padding_idx=0)
        self.type_emb = nn.Embedding(self.num_types, type_emb_dim, padding_idx=0)

        # Total concatenated width: 2 species + 4 moves + 4 move types + continuous vector
        in_dim = 2 * species_emb_dim + 4 * move_emb_dim + 4 * type_emb_dim + continuous_dim

        # Project mixed categorical/continuous representation into a normalized latent vector
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
            nn.Linear(features_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        """Embed categorical IDs, concatenate continuous features, and apply MLP."""
        species_ids = observations["species_ids"].long().clamp(0, self.num_species - 1)
        move_ids = observations["move_ids"].long().clamp(0, self.num_moves - 1)
        move_types = observations["move_types"].long().clamp(0, self.num_types - 1)

        # Flatten each embedding tensor from (batch, slots, emb_dim) to (batch, slots * emb_dim)
        batch_size = species_ids.shape[0]
        sp_vec = self.species_emb(species_ids).reshape(batch_size, -1)
        mv_vec = self.move_emb(move_ids).reshape(batch_size, -1)
        tp_vec = self.type_emb(move_types).reshape(batch_size, -1)
        cont_vec = observations["continuous"].float()

        combined = th.cat([sp_vec, mv_vec, tp_vec, cont_vec], dim=-1)
        return self.mlp(combined)


def build_maskable_ppo(
    env,
    ppo_config: PPOConfig | None = None,
    tensorboard_log: str | Path | None = None,
    features_dim: int = 256,
    net_arch: list[int] | None = None,
    device: str = "auto",
    verbose: int = 1,
) -> MaskablePPO:
    """Construct a MaskablePPO agent with PoBaFeaturesExtractor and split Actor/Critic heads."""
    cfg = ppo_config or PPOConfig()
    arch = net_arch or [256, 128]

    policy_kwargs = {
        "features_extractor_class": PoBaFeaturesExtractor,
        "features_extractor_kwargs": {"features_dim": features_dim},
        "net_arch": {"pi": arch, "vf": arch},
    }

    return MaskablePPO(
        "MultiInputPolicy",
        env,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        seed=cfg.seed,
        tensorboard_log=str(tensorboard_log) if tensorboard_log else None,
        policy_kwargs=policy_kwargs,
        device=device,
        verbose=verbose,
    )


@contextmanager
def _safe_zip_torch_load():
    """Buffer ZipExtFile streams into BytesIO to avoid PyTorch + Python 3.12 read errors."""
    orig_load = th.load

    def _wrapped_load(f, *args, **kwargs):
        if isinstance(f, zipfile.ZipExtFile):
            f = io.BytesIO(f.read())
        return orig_load(f, *args, **kwargs)

    th.load = _wrapped_load
    try:
        yield
    finally:
        th.load = orig_load


def load_maskable_ppo(
    path: str | Path,
    env=None,
    device: str = "auto",
    **kwargs,
) -> MaskablePPO:
    """Load a saved MaskablePPO checkpoint safely on Python 3.12 + PyTorch."""
    with _safe_zip_torch_load():
        return MaskablePPO.load(path, env=env, device=device, **kwargs)
