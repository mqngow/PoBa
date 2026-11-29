"""Battle state vector encoder (`BattleObservationEncoder`) for Showdown observations."""

import numpy as np
from gymnasium import spaces
from poke_env.battle import (
    AbstractBattle,
    Field,
    Move,
    MoveCategory,
    Pokemon,
    PokemonType,
    SideCondition,
    Status,
    Weather,
)
from poke_env.data import GenData, to_id_str

from poba.prob_tracker import ProbTracker

# Build deterministic Gen 9 vocabularies once at import time (0 reserved for unknown/empty)
_GEN9_DATA = GenData.from_gen(9)
SPECIES_TO_IDX: dict[str, int] = {
    to_id_str(name): idx for idx, name in enumerate(sorted(_GEN9_DATA.pokedex.keys()), start=1)
}
MOVE_TO_IDX: dict[str, int] = {
    to_id_str(name): idx for idx, name in enumerate(sorted(_GEN9_DATA.moves.keys()), start=1)
}
NUM_SPECIES = len(SPECIES_TO_IDX) + 1
NUM_MOVES = len(MOVE_TO_IDX) + 1

TYPE_LIST = list(PokemonType)
TYPE_TO_IDX: dict[PokemonType, int] = {t: idx for idx, t in enumerate(TYPE_LIST, start=1)}
NUM_TYPES = len(TYPE_LIST) + 1

STATUS_LIST = list(Status)
STATUS_TO_IDX: dict[Status, int] = {s: idx for idx, s in enumerate(STATUS_LIST)}
BASE_STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")
BOOST_STAT_KEYS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
CATEGORY_TO_IDX: dict[MoveCategory, int] = {
    MoveCategory.PHYSICAL: 0,
    MoveCategory.SPECIAL: 1,
    MoveCategory.STATUS: 2,
}
SIDE_CONDITIONS = (
    SideCondition.STEALTH_ROCK,
    SideCondition.SPIKES,
    SideCondition.TOXIC_SPIKES,
    SideCondition.STICKY_WEB,
    SideCondition.REFLECT,
    SideCondition.LIGHT_SCREEN,
    SideCondition.AURORA_VEIL,
    SideCondition.TAILWIND,
)

# Per-block continuous sizes: 42*2 active + 32 moves + 60 own team + 66 opp team + 33 field = 275
_ACTIVE_MON_DIM = 1 + len(TYPE_LIST) + len(BASE_STAT_KEYS) + len(BOOST_STAT_KEYS) + len(STATUS_LIST) + 1
_MOVE_FEAT_DIM = 8
_OWN_SLOT_DIM = 3 + len(STATUS_LIST)
_OPP_SLOT_DIM = 4 + len(STATUS_LIST)
_FIELD_DIM = 5 + 5 + 1 + len(SIDE_CONDITIONS) * 2 + 6
_BASE_CONTINUOUS_DIM = (
    _ACTIVE_MON_DIM * 2 + _MOVE_FEAT_DIM * 4 + _OWN_SLOT_DIM * 6 + _OPP_SLOT_DIM * 6 + _FIELD_DIM
)


def _encode_active_pokemon(pokemon: Pokemon | None) -> np.ndarray:
    """Encode active Pokémon HP, types, base stats, boosts, status, and Tera flag."""
    vec = np.zeros(_ACTIVE_MON_DIM, dtype=np.float32)
    if pokemon is None:
        return vec

    offset = 0
    vec[offset] = float(pokemon.current_hp_fraction)
    offset += 1

    # Multi-hot encode current types (accounts for Terastallization type changes)
    for poke_type in pokemon.types or ():
        if poke_type is not None and poke_type in TYPE_TO_IDX:
            vec[offset + TYPE_TO_IDX[poke_type] - 1] = 1.0
    offset += len(TYPE_LIST)

    # Normalize base stats by 255 and stat stages by 6
    base_stats = pokemon.base_stats or {}
    for i, stat in enumerate(BASE_STAT_KEYS):
        vec[offset + i] = float(base_stats.get(stat, 0)) / 255.0
    offset += len(BASE_STAT_KEYS)

    boosts = pokemon.boosts or {}
    for i, stat in enumerate(BOOST_STAT_KEYS):
        vec[offset + i] = float(boosts.get(stat, 0)) / 6.0
    offset += len(BOOST_STAT_KEYS)

    if pokemon.status in STATUS_TO_IDX:
        vec[offset + STATUS_TO_IDX[pokemon.status]] = 1.0
    offset += len(STATUS_LIST)

    vec[offset] = 1.0 if getattr(pokemon, "is_terastallized", False) else 0.0
    return vec


def _encode_move_features(move: Move | None, opp_active: Pokemon | None) -> np.ndarray:
    """Encode a single move's continuous properties and type effectiveness vs opponent."""
    vec = np.zeros(_MOVE_FEAT_DIM, dtype=np.float32)
    if move is None:
        return vec

    vec[0] = min(float(move.base_power) / 150.0, 2.0)
    # poke-env sets accuracy to True for never-miss moves like Swift/Aura Sphere
    acc = move.accuracy
    vec[1] = 1.0 if acc is True else float(acc)

    # Compute type multiplier safely against the opponent's active Pokémon
    eff = 1.0
    if opp_active is not None and move.type is not None:
        try:
            eff = float(opp_active.damage_multiplier(move))
        except (KeyError, TypeError, ValueError):
            eff = 1.0
    vec[2] = min(eff / 4.0, 1.0)

    if move.category in CATEGORY_TO_IDX:
        vec[3 + CATEGORY_TO_IDX[move.category]] = 1.0

    max_pp = getattr(move, "max_pp", 0) or 0
    curr_pp = getattr(move, "current_pp", 0) or 0
    vec[6] = float(curr_pp) / float(max_pp) if max_pp > 0 else 1.0
    vec[7] = float(getattr(move, "priority", 0)) / 5.0
    return vec


def _encode_field(battle: AbstractBattle) -> np.ndarray:
    """Encode weather, terrain, Trick Room, side conditions, and turn flags."""
    vec = np.zeros(_FIELD_DIM, dtype=np.float32)
    offset = 0

    weather = battle.weather or {}
    vec[offset + 0] = 1.0 if (Weather.SUNNYDAY in weather or Weather.DESOLATELAND in weather) else 0.0
    vec[offset + 1] = 1.0 if (Weather.RAINDANCE in weather or Weather.PRIMORDIALSEA in weather) else 0.0
    vec[offset + 2] = 1.0 if Weather.SANDSTORM in weather else 0.0
    vec[offset + 3] = 1.0 if (Weather.SNOWSCAPE in weather or Weather.HAIL in weather) else 0.0
    vec[offset + 4] = 1.0 if Weather.DELTASTREAM in weather else 0.0
    offset += 5

    fields = battle.fields or {}
    vec[offset + 0] = 1.0 if Field.ELECTRIC_TERRAIN in fields else 0.0
    vec[offset + 1] = 1.0 if Field.GRASSY_TERRAIN in fields else 0.0
    vec[offset + 2] = 1.0 if Field.MISTY_TERRAIN in fields else 0.0
    vec[offset + 3] = 1.0 if Field.PSYCHIC_TERRAIN in fields else 0.0
    vec[offset + 4] = 1.0 if Field.GRAVITY in fields else 0.0
    offset += 5

    vec[offset] = 1.0 if Field.TRICK_ROOM in fields else 0.0
    offset += 1

    # Encode side conditions (stacks normalized for Spikes/Toxic Spikes)
    for side in (battle.side_conditions or {}, battle.opponent_side_conditions or {}):
        for i, cond in enumerate(SIDE_CONDITIONS):
            if cond in side:
                raw = side[cond]
                if cond == SideCondition.SPIKES:
                    vec[offset + i] = min(float(raw) / 3.0, 1.0)
                elif cond == SideCondition.TOXIC_SPIKES:
                    vec[offset + i] = min(float(raw) / 2.0, 1.0)
                else:
                    vec[offset + i] = 1.0
        offset += len(SIDE_CONDITIONS)

    vec[offset + 0] = 1.0 if getattr(battle, "can_tera", False) else 0.0
    vec[offset + 1] = 1.0 if getattr(battle, "used_tera", False) else 0.0
    vec[offset + 2] = 1.0 if getattr(battle, "opponent_used_tera", False) else 0.0
    vec[offset + 3] = 1.0 if getattr(battle, "force_switch", False) else 0.0
    vec[offset + 4] = 1.0 if getattr(battle, "trapped", False) else 0.0
    vec[offset + 5] = min(float(getattr(battle, "turn", 0)) / 50.0, 2.0)
    return vec


class BattleObservationEncoder:
    """Converts a poke-env Battle into a Dict observation for MaskablePPO."""

    def __init__(self, prob_tracker: ProbTracker | None = None) -> None:
        self.prob_tracker = prob_tracker
        self.move_prob_dim = prob_tracker.move_vocab_size if prob_tracker else 0
        self.item_prob_dim = prob_tracker.item_vocab_size if prob_tracker else 0
        self.continuous_dim = _BASE_CONTINUOUS_DIM + self.move_prob_dim + self.item_prob_dim

        # Store categorical IDs as integer Box spaces so SB3 passes raw IDs to nn.Embedding
        self.observation_space = spaces.Dict(
            {
                "species_ids": spaces.Box(0, NUM_SPECIES - 1, shape=(2,), dtype=np.int64),
                "move_ids": spaces.Box(0, NUM_MOVES - 1, shape=(4,), dtype=np.int64),
                "move_types": spaces.Box(0, NUM_TYPES - 1, shape=(4,), dtype=np.int64),
                "continuous": spaces.Box(
                    -2.0, 2.0, shape=(self.continuous_dim,), dtype=np.float32
                ),
            }
        )

    def embed_battle(self, battle: AbstractBattle) -> dict[str, np.ndarray]:
        """Encode current Battle into categorical IDs and clipped float32 continuous features."""
        own_active = battle.active_pokemon
        opp_active = battle.opponent_active_pokemon

        # Categorical IDs for own & opponent active Pokémon species
        species_ids = np.zeros(2, dtype=np.int64)
        if own_active is not None:
            species_ids[0] = SPECIES_TO_IDX.get(to_id_str(own_active.species), 0)
        if opp_active is not None:
            species_ids[1] = SPECIES_TO_IDX.get(to_id_str(opp_active.species), 0)

        # Categorical IDs and types for own active Pokémon's 4 move slots
        move_ids = np.zeros(4, dtype=np.int64)
        move_types = np.zeros(4, dtype=np.int64)
        known_moves = list(own_active.moves.values())[:4] if own_active is not None else []
        move_feats = []
        for idx in range(4):
            move = known_moves[idx] if idx < len(known_moves) else None
            if move is not None:
                move_ids[idx] = MOVE_TO_IDX.get(to_id_str(move.id), 0)
                if move.type in TYPE_TO_IDX:
                    move_types[idx] = TYPE_TO_IDX[move.type]
            move_feats.append(_encode_move_features(move, opp_active))

        # Own 6 team slots summary
        own_team_vec = np.zeros(6 * _OWN_SLOT_DIM, dtype=np.float32)
        for slot, mon in enumerate(list((battle.team or {}).values())[:6]):
            base = slot * _OWN_SLOT_DIM
            own_team_vec[base + 0] = float(mon.current_hp_fraction)
            own_team_vec[base + 1] = 0.0 if mon.fainted else 1.0
            own_team_vec[base + 2] = 1.0 if mon.active else 0.0
            if mon.status in STATUS_TO_IDX:
                own_team_vec[base + 3 + STATUS_TO_IDX[mon.status]] = 1.0

        # Opponent 6 team slots summary (unrevealed slots default to full HP and alive)
        opp_team_vec = np.zeros(6 * _OPP_SLOT_DIM, dtype=np.float32)
        opp_mons = list((battle.opponent_team or {}).values())[:6]
        for slot in range(6):
            base = slot * _OPP_SLOT_DIM
            if slot < len(opp_mons):
                mon = opp_mons[slot]
                opp_team_vec[base + 0] = 1.0
                opp_team_vec[base + 1] = float(mon.current_hp_fraction)
                opp_team_vec[base + 2] = 0.0 if mon.fainted else 1.0
                opp_team_vec[base + 3] = 1.0 if mon.active else 0.0
                if mon.status in STATUS_TO_IDX:
                    opp_team_vec[base + 4 + STATUS_TO_IDX[mon.status]] = 1.0
            else:
                opp_team_vec[base + 1] = 1.0
                opp_team_vec[base + 2] = 1.0

        parts = [
            _encode_active_pokemon(own_active),
            _encode_active_pokemon(opp_active),
            *move_feats,
            own_team_vec,
            opp_team_vec,
            _encode_field(battle),
        ]

        # Append Smogon posterior move & item probability vectors for opponent active Pokémon
        if self.prob_tracker is not None:
            if opp_active is not None:
                move_probs, item_probs = self.prob_tracker.get_pokemon_vectors(opp_active)
            else:
                move_probs = np.zeros(self.move_prob_dim, dtype=np.float32)
                item_probs = np.zeros(self.item_prob_dim, dtype=np.float32)
            parts.extend([move_probs, item_probs])

        continuous = np.clip(np.concatenate(parts).astype(np.float32), -2.0, 2.0)
        return {
            "species_ids": species_ids,
            "move_ids": move_ids,
            "move_types": move_types,
            "continuous": continuous,
        }
