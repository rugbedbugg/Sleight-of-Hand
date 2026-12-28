"""Joint Bayesian posterior over canonical HU NLHE opponent archetypes."""

from __future__ import annotations

import math

from sleight_of_hand.holdem.profiles import Counts

ARCHETYPE_NAMES: tuple[str, ...] = (
    "gto",
    "station",
    "overfolder",
    "maniac",
    "value_heavy",
    "trapper",
)

# Anchored on GTO so balanced opponents stay on Nash until evidence accumulates.
ARCHETYPE_PRIOR: tuple[float, ...] = (0.45, 0.11, 0.11, 0.11, 0.11, 0.11)
_GTO_ONLY: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

# Tempered likelihood weight prevents over-snapping on correlated within-hand actions.
_LIKELIHOOD_TEMP = 0.55

# Bernoulli emission probabilities per (archetype, public feature).
ARCHETYPE_PARAMS: tuple[dict[str, float], ...] = (
    # 0: gto (balanced baseline)
    {
        "btn_open": 0.76,
        "btn_limp": 0.10,
        "bb_3bet": 0.16,
        "bb_fold_open": 0.32,
        "flop_bet": 0.56,
        "turn_bet": 0.48,
        "river_bet": 0.38,
        "fold_flop": 0.40,
        "fold_turn": 0.42,
        "fold_river": 0.43,
        "pf_raise": 0.13,
        "pf_donk": 0.06,
        "bet_overbet": 0.16,
    },
    # 1: station (passive calling station)
    {
        "btn_open": 0.60,
        "btn_limp": 0.28,
        "bb_3bet": 0.06,
        "bb_fold_open": 0.14,
        "flop_bet": 0.30,
        "turn_bet": 0.24,
        "river_bet": 0.20,
        "fold_flop": 0.14,
        "fold_turn": 0.16,
        "fold_river": 0.20,
        "pf_raise": 0.05,
        "pf_donk": 0.06,
        "bet_overbet": 0.06,
    },
    # 2: overfolder (fit-or-fold nit)
    {
        "btn_open": 0.52,
        "btn_limp": 0.14,
        "bb_3bet": 0.08,
        "bb_fold_open": 0.58,
        "flop_bet": 0.42,
        "turn_bet": 0.34,
        "river_bet": 0.28,
        "fold_flop": 0.66,
        "fold_turn": 0.64,
        "fold_river": 0.65,
        "pf_raise": 0.07,
        "pf_donk": 0.05,
        "bet_overbet": 0.10,
    },
    # 3: maniac (hyper-aggressive over-bettor / over-raiser)
    {
        "btn_open": 0.90,
        "btn_limp": 0.03,
        "bb_3bet": 0.34,
        "bb_fold_open": 0.16,
        "flop_bet": 0.80,
        "turn_bet": 0.72,
        "river_bet": 0.64,
        "fold_flop": 0.22,
        "fold_turn": 0.24,
        "fold_river": 0.28,
        "pf_raise": 0.34,
        "pf_donk": 0.26,
        "bet_overbet": 0.40,
    },
    # 4: value_heavy (tight low-bluff value bettor)
    {
        "btn_open": 0.42,
        "btn_limp": 0.08,
        "bb_3bet": 0.10,
        "bb_fold_open": 0.52,
        "flop_bet": 0.44,
        "turn_bet": 0.38,
        "river_bet": 0.32,
        "fold_flop": 0.46,
        "fold_turn": 0.46,
        "fold_river": 0.50,
        "pf_raise": 0.07,
        "pf_donk": 0.05,
        "bet_overbet": 0.14,
    },
    # 5: trapper (polarized check-raiser / slowplayer)
    {
        "btn_open": 0.72,
        "btn_limp": 0.10,
        "bb_3bet": 0.16,
        "bb_fold_open": 0.30,
        "flop_bet": 0.44,
        "turn_bet": 0.46,
        "river_bet": 0.44,
        "fold_flop": 0.34,
        "fold_turn": 0.34,
        "fold_river": 0.36,
        "pf_raise": 0.27,
        "pf_donk": 0.10,
        "bet_overbet": 0.26,
    },
)


def compute_archetype_posterior(counts: dict[str, Counts]) -> tuple[float, ...]:
    """Compute tempered Bayesian posterior probabilities over the 6 archetypes.

    Shrinks smoothly toward 100% GTO when total observed villain actions are small
    so early hands play pure Nash until clear exploitable evidence accumulates.
    """
    total_obs = sum(
        cnt.opportunities
        for feat, cnt in counts.items()
        if feat in ARCHETYPE_PARAMS[0] and cnt.opportunities > 0
    )
    if total_obs <= 0:
        return _GTO_ONLY

    log_probs: list[float] = []
    for k, params in enumerate(ARCHETYPE_PARAMS):
        lp = math.log(ARCHETYPE_PRIOR[k])
        ll = 0.0
        for feat, p in params.items():
            cnt = counts.get(feat)
            if cnt is None or cnt.opportunities <= 0:
                continue
            s = cnt.successes
            f = cnt.opportunities - s
            ll += s * math.log(p) + f * math.log(1.0 - p)
        log_probs.append(lp + _LIKELIHOOD_TEMP * ll)

    max_lp = max(log_probs)
    exps = [math.exp(lp - max_lp) for lp in log_probs]
    tot = sum(exps)
    if tot <= 1e-12:
        return _GTO_ONLY
    raw = tuple(e / tot for e in exps)
    conf = total_obs / (total_obs + 7.0)
    return tuple((1.0 - conf) * g + conf * r for g, r in zip(_GTO_ONLY, raw))
