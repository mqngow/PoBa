"""Gen 9 discrete action mapping and invalid action masking (`compute_action_mask`)."""

import numpy as np
from poke_env.battle import Battle
from poke_env.environment import SinglesEnv
from poke_env.player.battle_order import BattleOrder

# Compact Gen 9 action space (no Mega, Z-Move, or Dynamax slots):
# 0..5 = switch to team slot 0..5, 6..9 = move 0..3, 10..13 = Terastallize + move 0..3
ACTION_SPACE_SIZE = 14
COMPACT_TO_POKEENV = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 22, 23, 24, 25)
POKEENV_TO_COMPACT = {pokeenv_act: idx for idx, pokeenv_act in enumerate(COMPACT_TO_POKEENV)}


def compact_to_pokeenv_action(action: int | np.integer) -> np.int64:
    """Convert compact Gen 9 action index (0..13, or -1/-2) to poke-env action ID."""
    idx = int(action)
    if idx in (-2, -1):
        return np.int64(idx)
    if not 0 <= idx < ACTION_SPACE_SIZE:
        raise ValueError(f"Compact action {idx} out of range [0, {ACTION_SPACE_SIZE}).")
    # Return np.int64 because SinglesEnv.action_to_order calls action.item()
    return np.int64(COMPACT_TO_POKEENV[idx])


def pokeenv_to_compact_action(action: int | np.integer) -> np.int64:
    """Convert poke-env SinglesEnv action ID to compact Gen 9 action index."""
    raw = int(action)
    if raw in (-2, -1):
        return np.int64(raw)
    if raw not in POKEENV_TO_COMPACT:
        raise ValueError(f"Unsupported poke-env Gen 9 action ID: {raw}.")
    return np.int64(POKEENV_TO_COMPACT[raw])


def action_to_order(
    action: int | np.integer,
    battle: Battle,
    fake: bool = False,
    strict: bool = True,
) -> BattleOrder:
    """Translate a compact Gen 9 action index into a poke-env BattleOrder."""
    pokeenv_action = compact_to_pokeenv_action(action)
    return SinglesEnv.action_to_order(pokeenv_action, battle, fake=fake, strict=strict)


def order_to_action(
    order: BattleOrder,
    battle: Battle,
    fake: bool = False,
    strict: bool = True,
) -> np.int64:
    """Translate a poke-env BattleOrder into a compact Gen 9 action index."""
    pokeenv_action = SinglesEnv.order_to_action(order, battle, fake=fake, strict=strict)
    return pokeenv_to_compact_action(pokeenv_action)


def compute_action_mask(battle: Battle | None) -> np.ndarray:
    """Return a boolean mask of shape (14,) marking legal actions for MaskablePPO."""
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)

    # During wait states or finished battles, provide a safe dummy legal slot
    if (
        battle is None
        or getattr(battle, "finished", False)
        or getattr(battle, "wait", False)
        or getattr(battle, "_wait", False)
    ):
        mask[0] = True
        return mask

    # Prefer battle.valid_orders when populated so every True entry is strict-legal
    valid_orders = getattr(battle, "valid_orders", None)
    if valid_orders:
        for order in valid_orders:
            try:
                raw_action = int(
                    SinglesEnv.order_to_action(order, battle, fake=False, strict=False)
                )
            except (ValueError, AssertionError):
                continue
            compact_idx = POKEENV_TO_COMPACT.get(raw_action)
            if compact_idx is not None:
                mask[compact_idx] = True
    else:
        # Fallback for unit-test mocks without valid_orders: slice SinglesEnv mask
        full_mask = SinglesEnv.get_action_mask(battle)
        for compact_idx, pokeenv_idx in enumerate(COMPACT_TO_POKEENV):
            if pokeenv_idx < len(full_mask) and full_mask[pokeenv_idx]:
                mask[compact_idx] = True

    # Guard against empty masks (e.g. unexpected Struggle/edge states) so PPO never NaNs
    if not mask.any():
        mask[0] = True
    return mask
