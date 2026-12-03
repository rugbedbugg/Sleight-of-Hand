# Sleight-of-Hand

[CI](https://github.com/rugbedbugg/Sleight-of-Hand/actions/workflows/ci.yml)

**Calling the Bluff: An AI That Learns to Play Poker Without the Tells**

A heads-up Leduc hold'em agent built on Bayesian opponent modeling,
expectiminimax game-tree search, and genetic-algorithm strategy tuning.

A **ChipZen No-Limit Hold'em port** combines a context-aware heads-up
preflop policy with the five-parameter policy, Hold'em equity estimation
and legal bet sizing for later streets. See the
[setup, validation, and upload guide](docs/CHIPZEN.md).

## Architecture

```
engine/     immutable GameState; legal actions, betting, showdown, payoffs
   |
   +-- bayes/    P(opp card | history), Bayes' rule
   +-- search/   expectiminimax over the betting tree
   +-- ga/       evolves PolicyParams
        `-------> policy/heuristic.py :: action_probs()
```

All three techniques consume one function:
`policy/heuristic.py::action_probs(card, public, legal, to_call, params)`,
a sigmoid model of `P(action | hand, context)` over five real-valued
parameters (`value_bet_threshold`, `call_threshold`, `bluff_freq`,
`aggression`, `steepness`).

| Role | Consumer |
|---|---|
| Rule-based baseline policy | `agents/baselines.py::RuleBasedAgent` |
| Likelihood `P(action \| card)` in the Bayes update | `bayes/opponent_model.py` |
| Opponent-response model at opponent nodes | `search/expectiminimax.py` |
| Genome (5 genes, bounded in `ga/genome.py`) | `ga/evolve.py` |

Changing the parameters changes the baseline, the belief update, the
search's opponent model, and the GA phenotype at once.

### Search

`search/expectiminimax.py`, three node types:

* **MAX**: our decision. `max` over legal actions.
* **chance**: community card. Deck-weighted expectation.
* **opponent**: expectation under `action_probs`, not `min`.

The opponent's hidden card is fixed as a hypothesis and marginalized over
the Bayesian belief at the root. The betting tree is enumerated
exhaustively (no depth limit), which Leduc's size permits.

### Belief

`bayes/opponent_model.py::infer_belief` replays `state.history` from
scratch each decision, reading only `state.private[my_player]`. Prior is
deck combinatorics after removing our own card; updates are the action
likelihood from `action_probs`, plus a hypergeometric update on the
community reveal.

## Repository layout

```
sleight_of_hand/
  - engine/       Leduc rules engine (pure functions over immutable GameState)
  - policy/       the shared parametrized heuristic policy (genome / likelihood / opponent model)
  - bayes/        Bayesian opponent model
  - search/       expectiminimax search
  - agents/       baselines (random, always-call, rule-based) + the full BayesSearchAgent
  - ga/           genetic algorithm (genome, selection, crossover, mutation, elitism)
  - eval/         evaluation harness (mbb/hand), belief-accuracy, ablation, exploitability
  - cli.py        shared --gamemode CLI helpers
  - holdem/       ChipZen No-Limit Hold'em policy, preflop/postflop, equity, and opponent memory
  - experiments/  research control plane, local simulator, supervisor, optimizer, and screening
  - solver_lab/   isolated river CFR+ teacher dataset generator and lookup adapter
bots/chipzen/     ChipZen runtime adapter, accounting observer, and container files
experiments/      reviewed research programmes, study manifests, and frozen specs
docs/             architecture specifications and research design notes
tests/            unit and contract tests for every component above
scripts/          experiment runners, diagnostics, and ChipZen staging scripts
demo.py           live demo: agent playing hands with belief state shown per decision
results/          generated plots, CSVs, and the GA's best genome (produced by scripts/)
```

## Setup

Dependencies are declared in `pyproject.toml` and locked in the committed
`uv.lock`; [uv](https://docs.astral.sh/uv/) manages both:

```bash
uv sync --locked                  # .venv from the lock; fails if it is stale
uv run python -m pytest tests/ -q
```

`uv sync` installs the default `dev` group (pytest, the pinned Ruff and the
`chipzen` group) and installs the project editably, exposing `research`.
`uv sync --no-dev` installs the project and its NumPy/Matplotlib dependencies;
research execution needs the default development/Chipzen environment.
Change dependencies with `uv add` / `uv remove` (or edit `pyproject.toml`
and run `uv lock`) and commit `uv.lock` with the change. Plain `uv run` is
the normal workflow; `uv run --no-project` is no longer needed. The
commands below assume `uv run` or an activated `.venv`.

## Approved research

The separate [solver-guided M1 lab](sleight_of_hand/solver_lab/README.md)
generates small, pinned river CFR+ teacher datasets and exposes an exact
research lookup adapter. It does not train or change the competition policy.
Its [engineering report](sleight_of_hand/solver_lab/REPORT.md) records the
supported abstraction, independent checks, limitations and reproduction commands.

```bash
uv run research status
uv run research plan
uv run research auto
```

The [research supervisor](experiments/README.md) executes the reviewed
[programme](experiments/programme.json), resumes unfinished fixed work,
verifies evidence, and records non-binding conclusions. Missing Chipzen
credentials block online work while eligible local work continues. Production
is locked: no policy change, promotion, or deployment occurs. The reviewed
[bounded optimizer](experiments/OPTIMIZER.md) may propose new immutable local
trials inside O0001's approved search space and fixed budget, and runs O0002's
predeclared [Resolution-V interaction screen](experiments/SCREENING.md) of the
same five parameters once O0001 is complete with no detected improvement.
Each `auto` cycle advances at most one campaign batch (a search generation,
the screening batch, or a held-out confirmation).
Inspect `plan` before executing the programme. Use `research run E0003` or
`research analyze E0003` for one approved experiment, and `--json` for structured
output. All commands support `--programme` and `--root` after the subcommand.
Use `research optimize O0001` to advance only that campaign. Research
recommendations remain non-binding, including a PROMISING confirmation.

## Running things

The legacy Leduc entry points take `--gamemode` to select the variant. Only `leduc` is
implemented today; `deuce27` and `mini27` are specified in
[`docs/SPEC.md`](docs/SPEC.md) and rejected with an explanatory message
until they land.

```bash
# unit tests (engine, policy, Bayes model, search, GA, eval) -- ~10s
pytest tests/ -q

# live demo: watch the agent play, with belief state and search EVs per decision
python demo.py --hands 5 --seed 1
python demo.py --gamemode leduc --hands 5 --seed 1   # equivalent; leduc is the default

# run everything and populate results/ (takes a few minutes; runs the
# steps below in order)
python scripts/run_all_experiments.py
```

Or run individual experiments:

```bash
python scripts/run_ga.py --population 40 --generations 30      # -> results/ga_fitness_curve.png, ga_best_genome.json
python scripts/run_baseline_eval.py --hands 4000                # -> results/win_rate_matrix.{csv,png}
python scripts/plot_belief_convergence.py                       # -> results/belief_convergence.png
python scripts/ablation.py                                      # -> results/ablation.png
python scripts/run_exploitability.py                            # -> results/exploitability.png (optional/advanced)
```

## Evaluation

Win rates in **mbb/hand** (milli-big-blinds per hand). Leduc antes rather
than blinds, so `BIG_BLIND` is pegged to the round-1 bet size (2 chips):
`mbb = 1000 * chips_won_per_hand / 2`.

| Experiment | Script | Output |
|---|---|---|
| Round-robin win rate | `run_baseline_eval.py` | `win_rate_matrix.{csv,png}` |
| Belief convergence | `plot_belief_convergence.py` | `belief_convergence.png` |
| GA fitness | `run_ga.py` | `ga_fitness_curve.png`, `ga_best_genome.json` |
| Bayes ablation | `ablation.py` | `ablation.png` |
| Exploitability | `run_exploitability.py` | `exploitability.png` |

**Win rate.** `eval/harness.py::play_match` alternates seat 0 every hand to
cancel positional asymmetry and returns per-hand mean and standard error.
`MatchResult.__str__` renders a normal-approximation 95% interval
(1.96 SE). `round_robin` plays each unordered pair once and mirrors.

**Belief convergence.** `eval/belief_accuracy.py` records
`P(opponent's true card)` after every observation (each opponent action,
plus the community reveal), averaged across hands. Both seats play the
same `RULE_BASED_PARAMS`, so the likelihood is exactly matched to the
generative process: this measures calibration under a correctly specified
model, not robustness to model mismatch.

**GA fitness.** Fitness is mean mbb/hand over `n_hands_per_opponent`
against a fixed pool (`random`, `always_call`, `rule_based`), blended
`0.75 / 0.25` with a match against the previous generation's champion
(`GAConfig.coevolve_frac`). The pool is held fixed across generations so
the curve is a comparable trend. Best/mean/worst reported per generation.

**Ablation.** One `BayesSearchAgent`, `use_bayes=True` vs `False`. The
disabled arm keeps the deck-combinatoric prior and the community-card
conditioning and drops only the action-likelihood updates, isolating the
value of observing betting behaviour.

**Exploitability.** `eval/exploitability.py` estimates a **lower bound**
on a fixed strategy `sigma`'s exploitability: a `BayesSearchAgent` with
both its likelihood model and its opponent model set to `sigma`, scored by
realized mbb/hand over Monte Carlo hands. Not a true best response: the
search takes `max` inside each fixed card hypothesis, so future decisions
are clairvoyant (strategy fusion). Also single-sided, against one
stationary strategy, not two-sided Nash exploitability
## Results

Artifacts are in `results/` (regenerate with `python scripts/run_all_experiments.py`).

## License

[MIT](LICENSE).
