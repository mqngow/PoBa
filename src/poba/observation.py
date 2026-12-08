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

# Per-block continuous sizes:
# Active (42*2=84) + Moves (13*4=52) + Own Team (33*6=198) + Opp Team (11*6=66) + Field (35) = 435
_ACTIVE_MON_DIM = 1 + len(TYPE_LIST) + len(BASE_STAT_KEYS) + len(BOOST_STAT_KEYS) + len(STATUS_LIST) + 1
_MOVE_FEAT_DIM = 13
_OWN_SLOT_DIM = 3 + len(STATUS_LIST) + len(TYPE_LIST) + 3
_OPP_SLOT_DIM = 4 + len(STATUS_LIST)
_FIELD_DIM = 5 + 5 + 1 + len(SIDE_CONDITIONS) * 2 + 8
_BASE_CONTINUOUS_DIM = (
    _ACTIVE_MON_DIM * 2 + _MOVE_FEAT_DIM * 4 + _OWN_SLOT_DIM * 6 + _OPP_SLOT_DIM * 6 + _FIELD_DIM
)


def _boost_multiplier(stage: int) -> float:
    """Convert a Pokémon stat stage (-6..+6) to its battle multiplier."""
    stage = max(-6, min(6, int(stage)))
    return (2.0 + stage) / 2.0 if stage >= 0 else 2.0 / (2.0 - stage)


def _safe_type_multiplier(defender: Pokemon | None, attack) -> float:
    """Return defender's damage multiplier against a Move or PokemonType safely."""
    if defender is None or attack is None:
        return 1.0
    try:
        return float(defender.damage_multiplier(attack))
    except (KeyError, TypeError, ValueError):
        return 1.0


def _effective_speed(pokemon: Pokemon | None) -> float:
    """Estimate active Pokémon speed using base speed, stat boost, and paralysis."""
    if pokemon is None:
        return 0.0
    base_spe = float((pokemon.base_stats or {}).get("spe", 80))
    boost = (pokemon.boosts or {}).get("spe", 0)
    spe = base_spe * _boost_multiplier(boost)
    # Paralysis halves speed in Gen 9
    if pokemon.status == Status.PAR:
        spe *= 0.5
    return spe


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


def _encode_move_features(
    move: Move | None,
    own_active: Pokemon | None,
    opp_active: Pokemon | None,
) -> tuple[np.ndarray, float]:
    """Encode a move's power, accuracy, type effectiveness, STAB, and estimated damage score."""
    vec = np.zeros(_MOVE_FEAT_DIM, dtype=np.float32)
    if move is None:
        return vec, 0.0

    base_power = float(move.base_power)
    vec[0] = min(base_power / 150.0, 2.0)

    # poke-env sets accuracy to True for never-miss moves like Swift/Aura Sphere
    acc = 1.0 if move.accuracy is True else float(move.accuracy)
    vec[1] = acc

    # Compute type effectiveness against the opponent's active Pokémon
    eff = _safe_type_multiplier(opp_active, move) if move.type is not None else 1.0
    vec[2] = min(eff / 4.0, 1.0)

    if move.category in CATEGORY_TO_IDX:
        vec[3 + CATEGORY_TO_IDX[move.category]] = 1.0

    max_pp = getattr(move, "max_pp", 0) or 0
    curr_pp = getattr(move, "current_pp", 0) or 0
    vec[6] = float(curr_pp) / float(max_pp) if max_pp > 0 else 1.0
    vec[7] = float(getattr(move, "priority", 0)) / 5.0

    # Explicit STAB, immunity, and super-effective indicators for faster policy learning
    own_types = tuple(t for t in (getattr(own_active, "types", None) or ()) if t is not None)
    is_stab = move.type is not None and move.type in own_types
    is_damaging = move.category != MoveCategory.STATUS and base_power > 0.0

    vec[8] = 1.0 if is_stab else 0.0
    vec[9] = 1.0 if (is_damaging and eff == 0.0) else 0.0
    vec[10] = 1.0 if (is_damaging and eff >= 2.0) else 0.0

    # Estimated damage score combining power, STAB, effectiveness, accuracy, and offense/defense ratio
    est_damage = 0.0
    if is_damaging and eff > 0.0:
        stab_mult = 1.5 if is_stab else 1.0
        stat_ratio = 1.0
        if own_active is not None and opp_active is not None:
            own_stats = own_active.base_stats or {}
            opp_stats = opp_active.base_stats or {}
            own_boosts = own_active.boosts or {}
            opp_boosts = opp_active.boosts or {}
            if move.category == MoveCategory.PHYSICAL:
                atk = float(own_stats.get("atk", 80)) * _boost_multiplier(own_boosts.get("atk", 0))
                dfn = float(opp_stats.get("def", 80)) * _boost_multiplier(opp_boosts.get("def", 0))
                # Burn halves physical damage
                if own_active.status == Status.BRN:
                    atk *= 0.5
            else:
                atk = float(own_stats.get("spa", 80)) * _boost_multiplier(own_boosts.get("spa", 0))
                dfn = float(opp_stats.get("spd", 80)) * _boost_multiplier(opp_boosts.get("spd", 0))
            stat_ratio = float(np.clip(atk / max(dfn, 1.0), 0.25, 4.0))
        est_damage = float(min((base_power * stab_mult * eff * acc * stat_ratio) / 300.0, 2.0))
    vec[11] = est_damage
    # vec[12] is populated after all 4 moves are scored to flag the highest-damage slot
    return vec, est_damage


def _encode_own_team(battle: AbstractBattle, opp_active: Pokemon | None) -> np.ndarray:
    """Encode all 6 own team slots including types and offensive/defensive switch matchups."""
    vec = np.zeros(6 * _OWN_SLOT_DIM, dtype=np.float32)
    opp_types = tuple(t for t in (getattr(opp_active, "types", None) or ()) if t is not None)
    opp_spe = float((getattr(opp_active, "base_stats", None) or {}).get("spe", 80))

    for slot, mon in enumerate(list((battle.team or {}).values())[:6]):
        base = slot * _OWN_SLOT_DIM
        vec[base + 0] = float(mon.current_hp_fraction)
        vec[base + 1] = 0.0 if mon.fainted else 1.0
        vec[base + 2] = 1.0 if mon.active else 0.0
        if mon.status in STATUS_TO_IDX:
            vec[base + 3 + STATUS_TO_IDX[mon.status]] = 1.0

        # Multi-hot encode teammate's types so the agent can choose type-advantaged switches
        type_offset = base + 3 + len(STATUS_LIST)
        mon_types = tuple(t for t in (mon.types or ()) if t is not None)
        for poke_type in mon_types:
            if poke_type in TYPE_TO_IDX:
                vec[type_offset + TYPE_TO_IDX[poke_type] - 1] = 1.0

        matchup_offset = type_offset + len(TYPE_LIST)
        if opp_active is not None and not mon.fainted:
            # Offensive matchup: best type multiplier from this teammate's moves (or STAB types)
            mon_moves = [
                m for m in (mon.moves or {}).values() if m.category != MoveCategory.STATUS
            ]
            if mon_moves:
                best_off = max(_safe_type_multiplier(opp_active, m) for m in mon_moves)
            elif mon_types:
                best_off = max(_safe_type_multiplier(opp_active, t) for t in mon_types)
            else:
                best_off = 1.0
            vec[matchup_offset + 0] = min(best_off / 4.0, 1.0)

            # Defensive threat: worst type multiplier from opponent's STAB types against this teammate
            if opp_types:
                worst_def = max(_safe_type_multiplier(mon, t) for t in opp_types)
            else:
                worst_def = 1.0
            vec[matchup_offset + 1] = min(worst_def / 4.0, 1.0)

            # Relative speed advantage of this teammate against the active opponent
            mon_spe = float((mon.base_stats or {}).get("spe", 80))
            vec[matchup_offset + 2] = min(mon_spe / max(opp_spe, 1.0), 2.0)

    return vec


def _encode_field(battle: AbstractBattle) -> np.ndarray:
    """Encode weather, terrain, Trick Room, side conditions, and tactical comparison flags."""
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

    # Tactical summary scalars: active speed differential and alive Pokémon count differential
    spe_diff = _effective_speed(battle.active_pokemon) - _effective_speed(
        battle.opponent_active_pokemon
    )
    vec[offset + 6] = float(np.clip(spe_diff / 200.0, -2.0, 2.0))

    own_fainted = sum(1 for m in (battle.team or {}).values() if m.fainted)
    opp_fainted = sum(1 for m in (battle.opponent_team or {}).values() if m.fainted)
    vec[offset + 7] = float((6 - own_fainted) - (6 - opp_fainted)) / 6.0
    return vec


class BattleObservationEncoder:
    """Converts a poke-env Battle into a Dict observation for MaskablePPO."""

    def __init__(self, prob_tracker: ProbTracker | None = None) -> None:
        self.prob_tracker = prob_tracker
        self.move_prob_dim = prob_tracker.move_vocab_size if prob_tracker else 0
        self.item_prob_dim = prob_tracker.item_vocab_size if prob_tracker else 0
        self.prob_dim = self.move_prob_dim + self.item_prob_dim
        self.continuous_dim = _BASE_CONTINUOUS_DIM

        # Separate prob_features into its own key so PoBaFeaturesExtractor can compress it cleanly
        obs_spaces: dict[str, spaces.Space] = {
            "species_ids": spaces.Box(0, NUM_SPECIES - 1, shape=(2,), dtype=np.int64),
            "move_ids": spaces.Box(0, NUM_MOVES - 1, shape=(4,), dtype=np.int64),
            "move_types": spaces.Box(0, NUM_TYPES - 1, shape=(4,), dtype=np.int64),
            "continuous": spaces.Box(-2.0, 2.0, shape=(self.continuous_dim,), dtype=np.float32),
        }
        if self.prob_dim > 0:
            obs_spaces["prob_features"] = spaces.Box(
                0.0, 1.0, shape=(self.prob_dim,), dtype=np.float32
            )
        self.observation_space = spaces.Dict(obs_spaces)

    def embed_battle(self, battle: AbstractBattle) -> dict[str, np.ndarray]:
        """Encode current Battle into categorical IDs, continuous state, and ProbTracker vector."""
        own_active = battle.active_pokemon
        opp_active = battle.opponent_active_pokemon

        # Categorical IDs for own & opponent active Pokémon species
        species_ids = np.zeros(2, dtype=np.int64)
        if own_active is not None:
            species_ids[0] = SPECIES_TO_IDX.get(to_id_str(own_active.species), 0)
        if opp_active is not None:
            species_ids[1] = SPECIES_TO_IDX.get(to_id_str(opp_active.species), 0)

        # Categorical IDs, types, and estimated damage scores for own active's 4 moves
        move_ids = np.zeros(4, dtype=np.int64)
        move_types = np.zeros(4, dtype=np.int64)
        known_moves = list(own_active.moves.values())[:4] if own_active is not None else []
        move_feats: list[np.ndarray] = []
        damages: list[float] = []
        for idx in range(4):
            move = known_moves[idx] if idx < len(known_moves) else None
            if move is not None:
                move_ids[idx] = MOVE_TO_IDX.get(to_id_str(move.id), 0)
                if move.type in TYPE_TO_IDX:
                    move_types[idx] = TYPE_TO_IDX[move.type]
            feat, dmg = _encode_move_features(move, own_active, opp_active)
            move_feats.append(feat)
            damages.append(dmg)

        # Flag the highest estimated-damage move slot as a direct signal to the policy
        best_dmg = max(damages, default=0.0)
        if best_dmg > 0.0:
            best_idx = damages.index(best_dmg)
            move_feats[best_idx][12] = 1.0

        # Own 6 team slots with bench types and switch matchup features
        own_team_vec = _encode_own_team(battle, opp_active)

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
        continuous = np.clip(np.concatenate(parts).astype(np.float32), -2.0, 2.0)

        obs: dict[str, np.ndarray] = {
            "species_ids": species_ids,
            "move_ids": move_ids,
            "move_types": move_types,
            "continuous": continuous,
        }

        # Populate separate Smogon probability vector when ProbTracker is configured
        if self.prob_tracker is not None and self.prob_dim > 0:
            if opp_active is not None:
                move_probs, item_probs = self.prob_tracker.get_pokemon_vectors(opp_active)
            else:
                move_probs = np.zeros(self.move_prob_dim, dtype=np.float32)
                item_probs = np.zeros(self.item_prob_dim, dtype=np.float32)
            obs["prob_features"] = np.clip(
                np.concatenate([move_probs, item_probs]).astype(np.float32), 0.0, 1.0
            )
        return obs
