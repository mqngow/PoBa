"""Frozen checkpoint opponent player and step-by-step self-play curriculum callback."""

import random
from dataclasses import dataclass
from pathlib import Path

from poke_env.battle import AbstractBattle
from poke_env.player import (
    MaxBasePowerPlayer,
    Player,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)
from poke_env.player.battle_order import BattleOrder
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from poba.action_mask import action_to_order, compute_action_mask
from poba.config import BATTLE_FORMAT
from poba.network import load_maskable_ppo
from poba.observation import BattleObservationEncoder
from poba.prob_tracker import ProbTracker


class CheckpointOpponent(Player):
    """Offline poke-env Player backed by a frozen MaskablePPO checkpoint."""

    def __init__(
        self,
        model: MaskablePPO | str | Path,
        encoder: BattleObservationEncoder | None = None,
        deterministic: bool = False,
        device: str = "cpu",
        battle_format: str = BATTLE_FORMAT,
        start_listening: bool = False,
        **player_kwargs,
    ) -> None:
        super().__init__(
            battle_format=battle_format,
            start_listening=start_listening,
            **player_kwargs,
        )
        self.encoder = encoder or BattleObservationEncoder(ProbTracker.from_file())
        self.deterministic = deterministic
        self.device = device
        self._loaded_path: Path | None = None

        if isinstance(model, MaskablePPO):
            self.model = model
        else:
            self.model = load_maskable_ppo(model, device=self.device)
            self._loaded_path = Path(model)

    def load_checkpoint(self, path: str | Path) -> None:
        """Reload model weights from disk only when switching to a different checkpoint."""
        target = Path(path)
        if target == self._loaded_path:
            return
        self.model = load_maskable_ppo(target, device=self.device)
        self._loaded_path = target

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Encode current battle, apply legal action mask, and return a BattleOrder."""
        obs = self.encoder.embed_battle(battle)
        mask = compute_action_mask(battle)
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=self.deterministic)
        return action_to_order(int(action), battle, fake=False, strict=False)


class OpponentPoolPlayer(Player):
    """Multiplexes between Phase A heuristics and Phase B self-play checkpoints."""

    def __init__(
        self,
        encoder: BattleObservationEncoder,
        checkpoint_prob: float = 0.8,
        max_pool_size: int = 20,
        seed: int = 42,
        battle_format: str = BATTLE_FORMAT,
        deterministic_checkpoints: bool = False,
        device: str = "cpu",
    ) -> None:
        super().__init__(battle_format=battle_format, start_listening=False)
        self.encoder = encoder
        self.checkpoint_prob = checkpoint_prob
        self.max_pool_size = max_pool_size
        self.deterministic_checkpoints = deterministic_checkpoints
        self.device = device
        self._rng = random.Random(seed)

        # Keep offline baseline bots ready without extra Showdown WebSocket connections
        self.heuristics: dict[str, Player] = {
            "random": RandomPlayer(battle_format=battle_format, start_listening=False),
            "max_power": MaxBasePowerPlayer(battle_format=battle_format, start_listening=False),
            "simple_heuristics": SimpleHeuristicsPlayer(
                battle_format=battle_format, start_listening=False
            ),
        }

        self.checkpoint_paths: list[Path] = []
        self._checkpoint_opponent: CheckpointOpponent | None = None
        self.fixed_opponent_name: str | None = "random"
        self._active_opponent: Player = self.heuristics["random"]
        self.last_opponent_label: str = "random"

    def set_fixed_opponent(self, name: str | None) -> None:
        """Pin a heuristic opponent for Phase A, or pass None for Phase B pool sampling."""
        if name is not None and name not in self.heuristics:
            raise ValueError(f"Unknown heuristic opponent {name!r}.")
        self.fixed_opponent_name = name

    def add_checkpoint(self, path: Path) -> None:
        """Register a new checkpoint snapshot and trim pool to the newest max_pool_size."""
        self.checkpoint_paths.append(Path(path))
        if len(self.checkpoint_paths) > self.max_pool_size:
            self.checkpoint_paths = self.checkpoint_paths[-self.max_pool_size :]

    def select_next_opponent(self) -> Player:
        """Pick the opponent for the next battle based on curriculum phase."""
        if self.fixed_opponent_name is not None:
            self.last_opponent_label = f"heuristic:{self.fixed_opponent_name}"
            return self.heuristics[self.fixed_opponent_name]

        # In self-play, sample past checkpoints with checkpoint_prob and heuristics otherwise
        if self.checkpoint_paths and self._rng.random() < self.checkpoint_prob:
            ckpt_path = self._rng.choice(self.checkpoint_paths)
            if self._checkpoint_opponent is None:
                self._checkpoint_opponent = CheckpointOpponent(
                    ckpt_path,
                    encoder=self.encoder,
                    deterministic=self.deterministic_checkpoints,
                    device=self.device,
                    battle_format=self.format,
                    start_listening=False,
                )
            else:
                self._checkpoint_opponent.load_checkpoint(ckpt_path)
            self.last_opponent_label = f"checkpoint:{ckpt_path.name}"
            return self._checkpoint_opponent

        heuristic_name = self._rng.choice(list(self.heuristics.keys()))
        self.last_opponent_label = f"heuristic:{heuristic_name}"
        return self.heuristics[heuristic_name]

    def reset_battles(self) -> None:
        """Select a fresh opponent for the upcoming episode when SingleAgentWrapper resets."""
        super().reset_battles()
        self._active_opponent = self.select_next_opponent()
        self._active_opponent.reset_battles()

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Delegate move selection to the currently sampled opponent."""
        return self._active_opponent.choose_move(battle)


class SelfPlayCallback(BaseCallback):
    """Periodically saves policy snapshots and registers them in OpponentPoolPlayer."""

    def __init__(
        self,
        opponent_pool: OpponentPoolPlayer,
        checkpoint_dir: Path,
        save_freq: int = 10_000,
        prefix: str = "selfplay",
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.opponent_pool = opponent_pool
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_freq = save_freq
        self.prefix = prefix
        self._last_save_step = 0

    def _on_step(self) -> bool:
        # Trigger save whenever at least save_freq timesteps have elapsed since last snapshot
        if self.num_timesteps - self._last_save_step >= self.save_freq:
            self._last_save_step = self.num_timesteps
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = self.checkpoint_dir / f"{self.prefix}_{self.num_timesteps}.zip"
            self.model.save(ckpt_path)
            self.opponent_pool.add_checkpoint(ckpt_path)
            self.logger.record("self_play/pool_size", len(self.opponent_pool.checkpoint_paths))
            if self.verbose > 0:
                print(f"[SelfPlay] Saved checkpoint -> {ckpt_path}")
        return True


@dataclass(frozen=True)
class CurriculumStage:
    """Single stage in the Phase A warm-up -> Phase B self-play schedule."""

    name: str
    timesteps: int


def run_curriculum(
    model: MaskablePPO,
    opponent_pool: OpponentPoolPlayer,
    stages: list[CurriculumStage],
    checkpoint_dir: Path,
    save_freq: int = 10_000,
    tb_log_name: str = "poba",
) -> Path:
    """Execute sequential warm-up and self-play stages, returning the final checkpoint path."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    first_stage = True
    for stage in stages:
        if stage.timesteps <= 0:
            continue

        if stage.name == "self_play":
            # Seed the self-play pool with the current post-warmup policy before training
            seed_ckpt = ckpt_dir / "selfplay_init.zip"
            model.save(seed_ckpt)
            opponent_pool.add_checkpoint(seed_ckpt)
            opponent_pool.set_fixed_opponent(None)

            callback = SelfPlayCallback(
                opponent_pool=opponent_pool,
                checkpoint_dir=ckpt_dir,
                save_freq=save_freq,
                verbose=1,
            )
            model.learn(
                total_timesteps=stage.timesteps,
                callback=callback,
                reset_num_timesteps=first_stage,
                tb_log_name=tb_log_name,
            )
        else:
            opponent_pool.set_fixed_opponent(stage.name)
            model.learn(
                total_timesteps=stage.timesteps,
                reset_num_timesteps=first_stage,
                tb_log_name=tb_log_name,
            )
            model.save(ckpt_dir / f"stage_{stage.name}.zip")

        first_stage = False

    final_path = ckpt_dir / "final_model.zip"
    model.save(final_path)
    return final_path
