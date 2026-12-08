"""Step 3 unit tests and 200-battle local Showdown legal rollout integration test."""

import socket
from types import SimpleNamespace

import numpy as np
import pytest
from poke_env.battle import (
    Field,
    MoveCategory,
    PokemonType,
    SideCondition,
    Status,
    Weather,
)
from poke_env.player import RandomPlayer

from poba.action_mask import (
    ACTION_SPACE_SIZE,
    compact_to_pokeenv_action,
    compute_action_mask,
    pokeenv_to_compact_action,
)
from poba.config import (
    BATTLE_FORMAT,
    RANDBATS_STATS_PATH,
    SHOWDOWN_HOST,
    SHOWDOWN_PORT,
    get_local_server_config,
)
from poba.env import make_poba_env
from poba.observation import BattleObservationEncoder
from poba.prob_tracker import ProbTracker
from poba.reward import RewardCalculator, RewardConfig

SAMPLE_STATS = {
    "Charizard": {
        "roles": {
            "Fast Attacker": {
                "weight": 1.0,
                "abilities": {"Blaze": 1.0},
                "items": {"Heavy-Duty Boots": 1.0},
                "moves": {"Flamethrower": 1.0, "Hurricane": 1.0},
            }
        }
    }
}


class _WeakNamespace(SimpleNamespace):
    """SimpleNamespace subclass supporting weak references and identity hashing."""

    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _mock_move(move_id: str, power: int = 80, move_type: PokemonType = PokemonType.FIRE):
    """Build a lightweight mock Move object for unit tests."""
    return SimpleNamespace(
        id=move_id,
        base_power=power,
        accuracy=1.0,
        type=move_type,
        category=MoveCategory.SPECIAL,
        max_pp=16,
        current_pp=16,
        priority=0,
    )


def _mock_mon(
    species: str = "Charizard",
    hp_frac: float = 1.0,
    fainted: bool = False,
    active: bool = True,
    status: Status | None = None,
    moves: dict | None = None,
):
    """Build a lightweight mock Pokemon object for unit tests."""
    return SimpleNamespace(
        species=species,
        base_species=species.lower(),
        current_hp_fraction=hp_frac,
        fainted=fainted,
        active=active,
        status=status,
        types=[PokemonType.FIRE, PokemonType.FLYING],
        base_stats={"hp": 78, "atk": 84, "def": 78, "spa": 109, "spd": 85, "spe": 100},
        boosts={"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0},
        is_terastallized=False,
        moves=moves or {},
        available_z_moves=[],
        item=None,
        ability=None,
        damage_multiplier=lambda _m: 1.0,
    )


def _mock_battle(
    team: list,
    active_idx: int | None = 0,
    avail_moves: list | None = None,
    avail_switches: list | None = None,
    trapped: bool = False,
    can_tera: bool = False,
    wait: bool = False,
    finished: bool = False,
    won: bool = False,
    lost: bool = False,
):
    """Build a lightweight mock Battle object for unit tests."""
    team_dict = {f"p1: {m.species}_{i}": m for i, m in enumerate(team)}
    active = team[active_idx] if active_idx is not None else None
    return _WeakNamespace(
        gen=9,
        team=team_dict,
        opponent_team={},
        active_pokemon=active,
        opponent_active_pokemon=None,
        available_moves=avail_moves if avail_moves is not None else [],
        available_switches=avail_switches if avail_switches is not None else [],
        trapped=trapped,
        can_mega_evolve=False,
        can_z_move=False,
        can_dynamax=False,
        can_tera=can_tera,
        used_tera=False,
        opponent_used_tera=False,
        force_switch=active is None and not finished,
        wait=wait,
        _wait=wait,
        finished=finished,
        won=won,
        lost=lost,
        weather={},
        fields={},
        side_conditions={},
        opponent_side_conditions={},
        turn=1,
        valid_orders=[],
    )


def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP connection succeeds on host:port."""
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def test_action_index_roundtrip() -> None:
    """Verify compact Gen 9 action indices roundtrip cleanly with poke-env IDs."""
    for idx in range(ACTION_SPACE_SIZE):
        raw = compact_to_pokeenv_action(idx)
        assert isinstance(raw, np.int64)
        assert pokeenv_to_compact_action(raw) == idx
    assert compact_to_pokeenv_action(-1) == np.int64(-1)
    assert compact_to_pokeenv_action(-2) == np.int64(-2)


def test_action_mask_modes() -> None:
    """Verify action masks for normal, Choice-locked, trapped, forced switch, Tera, and wait."""
    m0 = _mock_move("flamethrower")
    m1 = _mock_move("hurricane", move_type=PokemonType.FLYING)
    lead = _mock_mon("Charizard", moves={"flamethrower": m0, "hurricane": m1})
    bench1 = _mock_mon("Venusaur", active=False)
    bench2 = _mock_mon("Blastoise", hp_frac=0.0, fainted=True, active=False)

    # Normal turn: 2 moves + 1 alive bench switch
    mask = compute_action_mask(
        _mock_battle([lead, bench1, bench2], avail_moves=[m0, m1], avail_switches=[bench1])
    )
    assert mask.shape == (ACTION_SPACE_SIZE,)
    assert mask.dtype == np.bool_
    assert np.array_equal(np.flatnonzero(mask), [1, 6, 7])

    # Choice lock: only move 0 is available
    choice_mask = compute_action_mask(
        _mock_battle([lead, bench1], avail_moves=[m0], avail_switches=[bench1])
    )
    assert np.array_equal(np.flatnonzero(choice_mask), [1, 6])

    # Trapped: switches must be masked out even if bench is alive
    trapped_mask = compute_action_mask(
        _mock_battle([lead, bench1], avail_moves=[m0, m1], avail_switches=[bench1], trapped=True)
    )
    assert np.array_equal(np.flatnonzero(trapped_mask), [6, 7])

    # Forced switch after faint: moves masked out, alive switch enabled
    forced_mask = compute_action_mask(
        _mock_battle([lead, bench1, bench2], active_idx=None, avail_switches=[bench1])
    )
    assert np.array_equal(np.flatnonzero(forced_mask), [1])

    # Terastallize available: enables Tera move slots 10..11 alongside 6..7
    tera_mask = compute_action_mask(
        _mock_battle([lead, bench1], avail_moves=[m0, m1], avail_switches=[bench1], can_tera=True)
    )
    assert np.array_equal(np.flatnonzero(tera_mask), [1, 6, 7, 10, 11])

    # Wait / finished state: always provides at least one True entry
    assert compute_action_mask(_mock_battle([lead], wait=True)).any()
    assert compute_action_mask(_mock_battle([lead], finished=True)).any()


def test_reward_calculator_shaped_and_sparse() -> None:
    """Verify incremental potential rewards under shaped=True and terminal-only sparse mode."""
    own = _mock_mon("Charizard", hp_frac=1.0)
    opp = _mock_mon("Venusaur", hp_frac=1.0)
    battle = _mock_battle([own])
    battle.opponent_team = {"p2: Venusaur": opp}

    # Initialize potential baseline on turn 1
    shaped_calc = RewardCalculator(RewardConfig(shaped=True))
    assert shaped_calc.calc_reward(battle) == pytest.approx(0.0)

    # Dealing 50% HP damage + burn should produce positive shaped reward
    opp.current_hp_fraction = 0.5
    opp.status = Status.BRN
    dmg_reward = shaped_calc.calc_reward(battle)
    assert dmg_reward > 0.0

    # Sparse mode must ignore mid-battle HP/status deltas and only fire +1/-1 on win/loss
    sparse_calc = RewardCalculator(RewardConfig(shaped=False))
    assert sparse_calc.calc_reward(battle) == pytest.approx(0.0)
    battle.won = True
    assert sparse_calc.calc_reward(battle) == pytest.approx(1.0)


def test_observation_encoder_space_and_ablation() -> None:
    """Verify observation_space containment, STAB/bench features, and ProbTracker ablation."""
    m0 = _mock_move("flamethrower", power=90, move_type=PokemonType.FIRE)
    m1 = _mock_move("earthquake", power=100, move_type=PokemonType.GROUND)
    own = _mock_mon("Charizard", moves={"flamethrower": m0, "earthquake": m1})
    bench = _mock_mon("Venusaur", active=False, moves={"sludgebomb": _mock_move("sludgebomb", 90, PokemonType.POISON)})
    opp = _mock_mon("Charizard", moves={"flamethrower": m0})
    # Charizard is immune to Ground (0x) and takes 0.5x from Fire
    opp.damage_multiplier = lambda m: 0.0 if getattr(m, "type", m) == PokemonType.GROUND else 0.5

    battle = _mock_battle([own, bench], avail_moves=[m0, m1], avail_switches=[bench])
    battle.opponent_active_pokemon = opp
    battle.opponent_team = {"p2: Charizard": opp}
    battle.weather = {Weather.SUNNYDAY: 1}
    battle.fields = {Field.TRICK_ROOM: 1}
    battle.opponent_side_conditions = {SideCondition.STEALTH_ROCK: 1}

    enc_on = BattleObservationEncoder(ProbTracker(SAMPLE_STATS, enabled=True))
    enc_off = BattleObservationEncoder(ProbTracker(SAMPLE_STATS, enabled=False))

    obs_on = enc_on.embed_battle(battle)
    obs_off = enc_off.embed_battle(battle)

    assert enc_on.observation_space.contains(obs_on)
    assert enc_off.observation_space.contains(obs_off)
    assert obs_on["species_ids"].dtype == np.int64
    assert obs_on["continuous"].dtype == np.float32
    assert "prob_features" in obs_on

    # Verify move 0 (STAB Flamethrower) is flagged as best damage & move 1 (Ground) as immune
    move0_offset = 42 * 2
    move1_offset = move0_offset + 13
    assert obs_on["continuous"][move0_offset + 8] == 1.0   # STAB flag
    assert obs_on["continuous"][move0_offset + 12] == 1.0  # best damage move flag
    assert obs_on["continuous"][move1_offset + 9] == 1.0   # immune flag
    assert obs_on["continuous"][move1_offset + 11] == 0.0  # zero estimated damage

    # Unrevealed Hurricane & Heavy-Duty Boots have positive probability when enabled, 0 when off
    assert obs_on["prob_features"].sum() > obs_off["prob_features"].sum()


def test_env_200_battle_random_legal_rollout() -> None:
    """Run 200 full gen9randombattle episodes sampling legal masked actions under strict=True."""
    if not _is_port_open(SHOWDOWN_HOST, SHOWDOWN_PORT):
        pytest.skip("Local Showdown server not running on localhost:8000")
    if not RANDBATS_STATS_PATH.exists():
        pytest.skip("Cached randbats stats JSON missing; run scripts/fetch_smogon_stats.py.")

    rng = np.random.default_rng(42)
    opponent = RandomPlayer(
        battle_format=BATTLE_FORMAT,
        server_configuration=get_local_server_config(),
    )
    env = make_poba_env(opponent=opponent, strict=True)

    try:
        for _ in range(200):
            obs, _ = env.reset()
            assert env.observation_space.contains(obs)
            done = False
            while not done:
                mask = env.action_masks()
                assert mask.shape == (ACTION_SPACE_SIZE,)
                assert mask.dtype == np.bool_
                assert mask.any()

                legal_actions = np.flatnonzero(mask)
                action = int(rng.choice(legal_actions))
                obs, reward, terminated, truncated, _ = env.step(action)
                assert env.observation_space.contains(obs)
                assert isinstance(reward, float)
                done = terminated or truncated
    finally:
        env.close()
