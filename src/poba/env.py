"""Gymnasium-compatible poke-env SinglesEnv, SingleAgentWrapper, and ActionMasker setup."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from poke_env.battle import AbstractBattle, Battle
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder
from poke_env.ps_client import ServerConfiguration
from sb3_contrib.common.wrappers import ActionMasker

from poba.action_mask import (
    ACTION_SPACE_SIZE,
    compute_action_mask,
)
from poba.action_mask import (
    action_to_order as _compact_action_to_order,
)
from poba.action_mask import (
    order_to_action as _compact_order_to_action,
)
from poba.config import BATTLE_FORMAT, EnvConfig, get_local_server_config
from poba.observation import BattleObservationEncoder
from poba.prob_tracker import ProbTracker
from poba.reward import RewardCalculator, RewardConfig


class PoBaSinglesEnv(SinglesEnv):
    """PettingZoo SinglesEnv configured for Gen 9 compact actions, masking, and PoBa state."""

    def __init__(
        self,
        encoder: BattleObservationEncoder | None = None,
        reward_calculator: RewardCalculator | None = None,
        *,
        battle_format: str = BATTLE_FORMAT,
        server_configuration: ServerConfiguration | None = None,
        strict: bool = True,
        **kwargs,
    ) -> None:
        self.encoder = encoder or BattleObservationEncoder(ProbTracker.from_file())
        self.reward_calculator = reward_calculator or RewardCalculator()

        super().__init__(
            battle_format=battle_format,
            server_configuration=server_configuration or get_local_server_config(),
            strict=strict,
            **kwargs,
        )

        # Override SinglesEnv default 26-action space with our compact 14-action Gen 9 space
        self.action_spaces = {
            agent: spaces.Discrete(ACTION_SPACE_SIZE) for agent in self.possible_agents
        }
        self.observation_spaces = {
            agent: spaces.Dict(
                {
                    "observation": self.encoder.observation_space,
                    "action_mask": spaces.Box(0, 1, shape=(ACTION_SPACE_SIZE,), dtype=np.int8),
                }
            )
            for agent in self.possible_agents
        }

    def embed_battle(self, battle: AbstractBattle) -> dict[str, np.ndarray]:
        """Convert battle state into the encoder's Dict observation."""
        return self.encoder.embed_battle(battle)

    def calc_reward(self, battle: AbstractBattle) -> float:
        """Compute incremental reward using the configured RewardCalculator."""
        return self.reward_calculator.calc_reward(battle)

    @staticmethod
    def action_to_order(
        action: np.int64, battle: Battle, fake: bool = False, strict: bool = True
    ) -> BattleOrder:
        """Convert compact Gen 9 action index into a poke-env BattleOrder."""
        return _compact_action_to_order(action, battle, fake=fake, strict=strict)

    @staticmethod
    def order_to_action(
        order: BattleOrder, battle: Battle, fake: bool = False, strict: bool = True
    ) -> np.int64:
        """Convert poke-env BattleOrder into a compact Gen 9 action index."""
        return _compact_order_to_action(order, battle, fake=fake, strict=strict)

    @staticmethod
    def get_action_mask(battle: Battle) -> list[int]:
        """Return compact 14-element 0/1 mask expected by PokeEnv.step/reset."""
        return compute_action_mask(battle).astype(np.int8).tolist()


class PoBaSingleAgentEnv(gym.Wrapper):
    """Unwraps PokeEnv's {'observation', 'action_mask'} dict for sb3-contrib ActionMasker."""

    def __init__(self, wrapped_env: SingleAgentWrapper, singles_env: PoBaSinglesEnv) -> None:
        super().__init__(wrapped_env)
        self._singles_env = singles_env
        self.observation_space = singles_env.encoder.observation_space
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)
        self._last_action_mask = np.ones(ACTION_SPACE_SIZE, dtype=bool)

    def _extract(self, obs_dict: dict) -> dict[str, np.ndarray]:
        """Cache boolean action mask and return only the model observation dict."""
        self._last_action_mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if not self._last_action_mask.any():
            self._last_action_mask[0] = True
        return obs_dict["observation"]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._singles_env.reward_calculator.reset()
        obs_dict, info = self.env.reset(seed=seed, options=options)
        return self._extract(obs_dict), info

    def step(self, action):
        obs_dict, reward, terminated, truncated, info = self.env.step(action)
        return self._extract(obs_dict), float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """Return latest legal action mask of shape (14,) and dtype bool."""
        return self._last_action_mask.copy()


def make_poba_env(
    opponent: Player,
    env_config: EnvConfig | None = None,
    reward_config: RewardConfig | None = None,
    prob_tracker: ProbTracker | None = None,
    server_configuration: ServerConfiguration | None = None,
    strict: bool = True,
    **env_kwargs,
) -> ActionMasker:
    """Build a complete MaskablePPO-ready Gen 9 Random Battles Gymnasium environment."""
    cfg = env_config or EnvConfig()
    rew_cfg = reward_config or RewardConfig(shaped=cfg.shaped_rewards)
    tracker = prob_tracker or ProbTracker.from_file(enabled=cfg.use_prob_tracker)

    encoder = BattleObservationEncoder(prob_tracker=tracker)
    reward_calc = RewardCalculator(config=rew_cfg)

    singles_env = PoBaSinglesEnv(
        encoder=encoder,
        reward_calculator=reward_calc,
        battle_format=cfg.battle_format,
        server_configuration=server_configuration or get_local_server_config(),
        strict=strict,
        **env_kwargs,
    )
    single_agent = SingleAgentWrapper(singles_env, opponent)
    poba_env = PoBaSingleAgentEnv(single_agent, singles_env)
    return ActionMasker(poba_env, lambda e: e.action_masks())
