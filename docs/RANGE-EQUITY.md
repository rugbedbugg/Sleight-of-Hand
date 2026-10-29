# Range-aware postflop equity v1

Season 6 measures postflop strength against a uniformly random hand. A
villain's bets therefore never make his hand look stronger. Range-aware
equity (`sleight_of_hand/holdem/ranges.py`) measures strength against a
weighted range rebuilt from the hand's public actions instead. It is **off by
default**.

It changes only the strength fed into the existing five-parameter formula.
Thresholds, `betting_params`, raise sizing, the preflop policy and
`ShoveModel` are unchanged. It is not a solver, CFR, a learned strategy or
opponent modelling across hands.

## Why

ChipZen's PLUMBER report on `chipzen-v3-preflop-rc2` (27 October 2026) found
preflop on target and the loss postflop:

- The bot won 36% of 1,000 simulated matches against Chatterbox (−230
  bb/100) and 58% against MercuryRetrograde (+225 bb/100).
- Preflop all-in calls netted +460bb of the −27,600bb loss to Chatterbox.
  Preflop folds cost at most about 2,500bb. The rest was lost in pots that
  reached a flop.
- Against Chatterbox the bot reached showdown 52% of the time and won 47%
  of those. It folded to a flop c-bet 21% of the time, against a 30–40%
  reference.
- Its postflop frequencies were the same against both opponents.

## Switching it on

| Surface | Default | Enabled by |
| --- | --- | --- |
| `HoldemAgent(..., range_equity=...)` / `SleightOfHandBot(..., range_equity=...)` | `False` | Passing `True` (a strict `bool`) |
| Research `ExperimentSpec.policy_config["range_equity"]` | absent = `False` | A spec declaring `true`. The local adapter forwards it |
| Uploaded Chipzen runtime (`bots/chipzen/bot.py:main`) | `False` | Never. There is no environment toggle |

Specs written before the key existed omit it. They parse to identical bytes
and hashes and mean `false`. With the flag off, `ranges.py` is never called.
Actions, amounts, RNG state and stderr are unchanged.

## The range

**Preflop width.** The villain's last preflop raise selects a top-`width`
region of the preflop strength order. The widths are the ones
`PreflopConfig` already assumes:

| Villain's last preflop raise | Width |
| --- | --- |
| First raise as button (an open) | `open_width` (80) |
| First raise as big blind after our limp (an iso-raise) | `iso_width` (40) |
| Second raise of the hand (a 3-bet) | `three_bet_width` (30) |
| Third raise or later | `four_bet_width` (10) |
| None (limp, check or call) | 100 |

Class weights come from `preflop.share_in_top`, so only the boundary class
mixes. Combos that share a card with our hole cards or the board are removed.

**Postflop narrowing.** On each street where the villain bet or raised, live
combos are ordered by made-hand strength on that street's board. The
strongest share of the current weight keeps full weight. Every other combo
keeps `bluff_floor` of its weight.

| Villain's strongest action on a street | Share kept at full weight |
| --- | --- |
| A first bet (`bet_top`) | 50% |
| A raise over our bet (`raise_top`) | 30% |

`bluff_floor` is 0.15. Hands of equal strength form one block. Only the
block on the boundary mixes, so the kept share is exact and tied hands are
never split. Checks and calls leave the weights unchanged. Showdown cards are
never read.

**Equity.** Each Monte Carlo trial draws one villain combo by weight and then
the unseen runout. Ties split the pot. The trial count is the existing
`samples` (128).

All constants live in the frozen `RangeConfig`. They are provisional
judgement, not solver or Nash values, and they have not been tuned.

## Properties

- One aggressive action never raises our equity. Its reweighting factor never
  increases with villain strength, so the narrowed range stochastically
  dominates the passive one. Tests check this exactly on the river.
- A raise is not always stricter than a bet for every hand. A raise keeps
  30% at full weight and drops the 30–50% band to the floor. A hand that
  loses to that band, such as a middle pocket pair, can gain equity.
- Weights depend only on the cards, the preflop width and the per-street
  aggression. `RangeEstimator` caches them per hand. That cache is bounded
  at 64 entries.
- Measured locally with 128 samples: a flop decision after a bet takes about
  23 ms, and a river decision after three narrowed streets about 60 ms.
  Season 6 takes 6–8 ms.

## Fail-closed behaviour

`diagnose_range` returns `None` with a reason, and the decision uses
Season 6's uniform estimate, when:

- the state is not a flop, turn or river (`not_postflop`)
- the table is not heads-up (`not_heads_up`)
- the cards overlap (`bad_cards`)
- the seats cannot be read (`bad_seats`)
- the history cannot be read (`unreadable_history`)
- no combo keeps weight (`empty_range`)

## Limitations

- Strength is the made hand on the current board. Draws get no credit, so
  semi-bluffs fall into the floor.
- Bet size is not used. A small bet and an overbet narrow the same way.
- The narrowing shares do not adapt to the opponent. A villain who bluffs
  far more than 15% of his air is under-called.
- The known covering-shove pot-odds defect in postflop `betting_params`
  (`tests/test_postflop_known_defects.py`) is unchanged.
- Multiway pots keep Season 6.

## Local ablation (pre-registered)

Four experiments in the standalone programme
[`experiments/range-equity-v1/programme.json`](../experiments/range-equity-v1/programme.json)
each play 300 matches × 400 hands per arm against one scripted opponent.
Evidence goes to `runs-range-equity-v1/`. The arms are `canonical` and
`range-equity`. They differ only in `range_equity` and use common random
numbers. The work is split by opponent so each analysis fits in memory. A
single eight-arm analysis would not fit on a 7 GB machine.

| Experiment | Opponent | Prediction (range-equity − canonical) |
| --- | --- | --- |
| E0007 | `wide_value_bettor` (new) | gain |
| E0008 | `tag_simple` | gain |
| E0009 | `random_legal` | no significant loss |
| E0010 | `calling_station` | no significant loss |

`wide_value_bettor` opens the strongest 80% as button. Postflop it bets
about two thirds of the pot with pair or better. Facing a bet it raises two
pair or better, calls a pair and folds otherwise. It bluffs 15% of its
unpaired hands when checked to. `tag_simple` bets pair or better and never
bluffs. These two bet in proportion to hand strength, which is what the range
assumes. `random_legal` bets at random, and `calling_station` never bets, so
narrowing has nothing true to learn from them.

Behaviour predictions:
- Fold to c-bet rises against `wide_value_bettor` and `tag_simple`.
- Fold to c-bet is unchanged against `calling_station`, which never bets.

A miss is reported as measured. The constants are not retuned on this
evidence.

## Results

All four experiments ran to the full 300 matches × 400 hands per arm.
Analyses are in `runs-range-equity-v1/analysis/`.

| Experiment | Opponent | Canonical bb/100 | Range-equity bb/100 | Paired difference (95% CI) | Verdict | Prediction |
| --- | --- | --- | --- | --- | --- | --- |
| E0007 | `wide_value_bettor` | −58.3 | +77.2 | +135.5 [+118.7, +152.3] | DIFFERENCE_DETECTED | gain: **met** |
| E0008 | `tag_simple` | −114.3 | +21.4 | +135.7 [+122.4, +148.9] | DIFFERENCE_DETECTED | gain: **met** |
| E0009 | `random_legal` | +569.2 | +244.9 | −324.3 [−343.1, −305.5] | DIFFERENCE_DETECTED | no significant loss: **missed** |
| E0010 | `calling_station` | +467.0 | +459.8 | −7.2 [−16.9, +2.6] | NO_DIFFERENCE_DETECTED | no significant loss: **met** |

Behaviour of our bot:

| Experiment | Fold to c-bet | Postflop aggression | Showdown rate | Matches won |
| --- | --- | --- | --- | --- |
| E0007 | 20.7% → 49.3% | 36.5% → 29.5% | 22.1% → 10.0% | 115 → 223 |
| E0008 | 27.0% → 54.7% | 33.2% → 27.6% | 11.4% → 5.4% | 70 → 168 |
| E0009 | 18.2% → 45.6% | 39.2% → 30.6% | 19.9% → 13.3% | 300 → 295 |
| E0010 | no c-bets faced | 44.2% → 44.1% | 93.4% → 93.4% | 300 → 300 |

Preflop frequencies are identical between arms in every experiment.

**Against value bettors** the gain is large and the same size against both
opponents. The canonical bot loses to both. It calls their bets with hands
that a uniform range overrates.

**Against `random_legal`** the cost is larger than either gain. That opponent
c-bets half the time regardless of strength. Range-equity reads each bet
as strength and folds to a c-bet 46% of the time. The 15% bluff floor
assumes far fewer bluffs than this opponent makes. This is the
"under-called" limitation above, measured. The bot still wins 295 of 300
matches.

**Against `calling_station`** nothing changes. It never bets, so the range
only narrows through preflop raises.

**Fold to c-bet** rose to 46–55% against every betting opponent. That is
above the 30–40% PLUMBER reference. A fixed narrowing over-folds against any
opponent who bluffs more than the floor assumes.

**Conclusion.** Range-equity v1 fixes the value-bettor leak. It is not safe
to ship with fixed constants. It needs a per-opponent bluff estimate before
promotion. The flag stays off. The constants were not retuned on this
evidence.
