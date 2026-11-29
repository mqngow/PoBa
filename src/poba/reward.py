"""Shaped turn-by-turn and sparse win/loss reward functions (for ablation studies)."""

from dataclasses import dataclass
from weakref import WeakKeyDictionary

from poke_env.battle import AbstractBattle


@dataclass(frozen=True)
class RewardConfig:
    """Configuration for potential-based turn-by-turn and terminal battle rewards."""

    shaped: bool = True
    victory_weight: float = 1.0
    hp_weight: float = 0.05
    fainted_weight: float = 0.10
    status_weight: float = 0.02
    team_size: int = 6


class RewardCalculator:
    """Computes step rewards from state potential differences and terminal outcomes."""

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()
        # Track the last potential value per battle without holding strong references
        self._last_value: WeakKeyDictionary[AbstractBattle, float] = WeakKeyDictionary()

    def compute_state_value(self, battle: AbstractBattle) -> float:
        """Compute scalar value of the current battle state."""
        cfg = self.config

        # Terminal win/loss reward applies in both shaped and sparse ablation modes
        terminal_value = 0.0
        if battle.won:
            terminal_value = cfg.victory_weight
        elif battle.lost:
            terminal_value = -cfg.victory_weight

        if not cfg.shaped:
            return terminal_value

        value = terminal_value

        # Credit remaining own HP and penalize own fainted or statused Pokémon
        for mon in battle.team.values():
            value += mon.current_hp_fraction * cfg.hp_weight
            if mon.fainted:
                value -= cfg.fainted_weight
            elif mon.status is not None:
                value -= cfg.status_weight
        value += max(0, cfg.team_size - len(battle.team)) * cfg.hp_weight

        # Penalize remaining opponent HP and reward opponent faints or status conditions
        for mon in battle.opponent_team.values():
            value -= mon.current_hp_fraction * cfg.hp_weight
            if mon.fainted:
                value += cfg.fainted_weight
            elif mon.status is not None:
                value += cfg.status_weight
        value -= max(0, cfg.team_size - len(battle.opponent_team)) * cfg.hp_weight

        return float(value)

    def calc_reward(self, battle: AbstractBattle) -> float:
        """Return incremental reward (current state value minus previous value)."""
        current_value = self.compute_state_value(battle)
        prev_value = self._last_value.get(battle, 0.0)
        self._last_value[battle] = current_value
        return float(current_value - prev_value)

    def reset(self, battle: AbstractBattle | None = None) -> None:
        """Clear stored potential history for one battle or all battles."""
        if battle is None:
            self._last_value.clear()
        else:
            self._last_value.pop(battle, None)
