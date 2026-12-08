"""Custom PyTorch feature extractor, LR schedule, and MaskablePPO builder for PoBa."""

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


class LinearLRSchedule:
    """Picklable linear learning rate decay schedule compatible with SB3 checkpointing."""

    def __init__(self, initial_lr: float, min_lr: float = 1e-5) -> None:
        self.initial_lr = float(initial_lr)
        self.min_lr = float(min_lr)

    def __call__(self, progress_remaining: float) -> float:
        """Interpolate linearly from initial_lr (progress=1.0) to min_lr (progress=0.0)."""
        return self.min_lr + float(progress_remaining) * (self.initial_lr - self.min_lr)


class PoBaFeaturesExtractor(BaseFeaturesExtractor):
    """Combines categorical embeddings, active battle features, and a ProbTracker bottleneck."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        features_dim: int = 256,
        species_emb_dim: int = 32,
        move_emb_dim: int = 16,
        type_emb_dim: int = 8,
        prob_emb_dim: int = 64,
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

        # Compress sparse Smogon move/item probabilities via a dedicated bottleneck branch
        self.has_prob_features = "prob_features" in observation_space.spaces
        if self.has_prob_features:
            prob_dim = int(observation_space["prob_features"].shape[0])
            self.prob_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(prob_dim, prob_emb_dim),
                nn.LayerNorm(prob_emb_dim),
                nn.ReLU(),
            )
            prob_out_dim = prob_emb_dim
        else:
            self.prob_encoder = None
            prob_out_dim = 0

        # Total width: 2 species + 4 moves + 4 move types + continuous state + compressed probs
        in_dim = (
            2 * species_emb_dim
            + 4 * move_emb_dim
            + 4 * type_emb_dim
            + continuous_dim
            + prob_out_dim
        )

        # Project mixed representation into a normalized latent feature vector
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
            nn.Linear(features_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        """Embed categorical IDs, compress ProbTracker vector, concatenate, and apply MLP."""
        species_ids = observations["species_ids"].long().clamp(0, self.num_species - 1)
        move_ids = observations["move_ids"].long().clamp(0, self.num_moves - 1)
        move_types = observations["move_types"].long().clamp(0, self.num_types - 1)

        batch_size = species_ids.shape[0]
        parts = [
            self.species_emb(species_ids).reshape(batch_size, -1),
            self.move_emb(move_ids).reshape(batch_size, -1),
            self.type_emb(move_types).reshape(batch_size, -1),
            observations["continuous"].float(),
        ]
        if self.prob_encoder is not None:
            parts.append(self.prob_encoder(observations["prob_features"].float()))

        return self.mlp(th.cat(parts, dim=-1))


def build_maskable_ppo(
    env,
    ppo_config: PPOConfig | None = None,
    tensorboard_log: str | Path | None = None,
    features_dim: int = 256,
    net_arch: list[int] | None = None,
    device: str = "auto",
    verbose: int = 1,
) -> MaskablePPO:
    """Construct a MaskablePPO agent with PoBaFeaturesExtractor and optional linear LR decay."""
    cfg = ppo_config or PPOConfig()
    arch = net_arch or [256, 128]

    # Use linear decay by default to stabilize late-stage policy convergence
    lr = (
        LinearLRSchedule(cfg.learning_rate, cfg.min_learning_rate)
        if cfg.lr_schedule == "linear"
        else cfg.learning_rate
    )

    policy_kwargs = {
        "features_extractor_class": PoBaFeaturesExtractor,
        "features_extractor_kwargs": {"features_dim": features_dim},
        "net_arch": {"pi": arch, "vf": arch},
    }

    return MaskablePPO(
        "MultiInputPolicy",
        env,
        learning_rate=lr,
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
