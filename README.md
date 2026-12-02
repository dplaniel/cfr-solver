# cfr-solver

A small, heavily commented **Counterfactual Regret Minimization** solver for
two toy games:

* **Rock-Paper-Scissors**: regret matching in its simplest form.
* **Kuhn poker**: the smallest game with real poker in it (bluffing,
  slow-playing, bluff-catching). Solved with vanilla CFR, chance-sampled
  Monte Carlo CFR, and CFR+.

The code is written for studying. Pure Python standard library, no
dependencies, and comments explain the *why* at every step.
[THEORY.md](THEORY.md) is the companion write-up covering the theory,
the derivations, and how this maps onto real poker solvers.

## Requirements

Python 3.9 or newer. Nothing to install. Run everything from this directory.

## Quick start

```sh
python -m cfr rps                       # regret matching self-play on RPS
python -m cfr kuhn                      # solve Kuhn poker with vanilla CFR
python -m cfr kuhn --variant cfr+       # ... with CFR+ (much faster)
python -m cfr compare                   # race all variants
python -m cfr play                      # play Kuhn poker against the solution
python -m unittest -v                   # run the tests (~2 s)
```

## Suggested study path

1. Read `cfr/regret_matching.py`, then `cfr/rps.py`. Run `python -m cfr rps`
   and watch the *current* strategy cycle while the *average* converges.
   (THEORY.md §2)
2. Read `cfr/game.py` and `cfr/kuhn.py` for how a game with hidden
   information is described to a solver. (§3)
3. Read `cfr/solver.py`, the CFR algorithm itself. Run
   `python -m cfr kuhn --show-current --show-regrets`. (§4)
4. Compare the output with the closed-form Kuhn equilibrium, and use `eval`
   to see how much "leaky" strategies lose. (§5)
5. Run `python -m cfr compare` and read about the variants. (§6)
6. Read §7 on how this scales up to real hold'em solvers, then try the
   exercises in §9.

## Commands

All commands accept `-h` for full help.

### `rps`: Rock-Paper-Scissors

```sh
python -m cfr rps [-n ITER] [--matrix standard|biased] [--payoffs 'a,b,c;d,e,f;g,h,i']
                  [--mode expected|sampled] [--opponent R,P,S] [--init-regret X]
                  [--extensive [--variant V] [--alternating]] [--log-every K] [--seed S]
```

| Option | Meaning |
|---|---|
| `--matrix biased` | Rock beats Scissors for +2 instead of +1. The equilibrium becomes (¼, ½, ¼). |
| `--payoffs` | Your own 3×3 payoff matrix for player 0 (rows and columns R, P, S; player 1 gets the negative). |
| `--mode expected` | Default. Exact expected-value regret updates, as CFR does. |
| `--mode sampled` | Players actually throw moves and learn from what happened. |
| `--opponent 0.4,0.3,0.3` | Learn against a fixed, non-adapting opponent. Converges to a best response instead of equilibrium. |
| `--init-regret 0` | Start from zero regret, i.e. uniform, which is already the standard game's equilibrium, so nothing moves. The default seeds small random regrets so the cycling is visible. |
| `--extensive` | Solve RPS with the generic extensive-form CFR solver instead, to show that it gives the same answer. Takes `--variant` and `--alternating`. |

There are three modes, each with its own flags: self-play (the default; `--mode`,
`--init-regret`), `--opponent` (no extra flags), and `--extensive`
(`--variant`, `--alternating`). Passing a flag that the chosen mode would
ignore is an error rather than a silent no-op.

### `kuhn`: solve Kuhn poker

```sh
python -m cfr kuhn [-n ITER] [--variant vanilla|chance-sampling|cfr+] [--alternating]
                   [--log-every K] [--show-current] [--show-regrets] [--show-br]
                   [--csv FILE] [--save FILE] [--seed S]
```

The command prints a convergence log (exploitability of the average strategy,
player 0's expected value, elapsed time), then the learned strategy for all 12
information sets, then a comparison with the known equilibrium family:

```
  infoset  situation                              action probabilities
  J:       Jack  | P0 first to act                check 0.777     bet 0.223
  ...
  quantity                         learned   theory              target
  P0 bets J (bluff) = alpha         0.2227   free in [0, 1/3]
  P0 bets K (value)                 0.6681   3*alpha             0.6682
  P0 calls with Q (bluff-catch)     0.5561   alpha + 1/3         0.5561
  ...
  game value for P0                -0.0556   -1/18              -0.0556
```

Infoset keys read `<my card>:<betting so far>`, with `p` = check/fold and
`b` = bet/call. So `Q:pb` means "I hold the Queen, I checked, opponent bet".

| Option | Meaning |
|---|---|
| `--variant` | `vanilla` (Zinkevich 2007), `chance-sampling` (Monte Carlo CFR), `cfr+` (Tammelin 2014). |
| `--alternating` | Update one player per tree walk. Always on for `cfr+`. |
| `--show-current` | Also print the last-iterate strategy σ_T, which is *not* the answer. |
| `--show-regrets` | Also print cumulative regrets per infoset. |
| `--show-br` | Also print each player's best response to the learned strategy. |
| `--csv FILE` | Write `iteration,exploitability,value_p0,seconds` for plotting. |
| `--save FILE` | Save the average strategy as JSON, for `eval` or `play --load`. |

Exploitability is in chips per hand: the average, over both seats, of how much
a perfect opponent wins above the game value. 0 means an exact equilibrium.

### `compare`: race the variants

```sh
python -m cfr compare [-n ITER] [--seed S]
```

Prints exploitability at log-spaced checkpoints for vanilla (simultaneous),
vanilla (alternating), chance-sampling and CFR+. `-n 100000` takes about
25 seconds.

### `eval`: grade a strategy

```sh
python -m cfr eval FILE [--show-br]      # a JSON written by `kuhn --save`
python -m cfr eval --alpha 0.25          # the closed-form equilibrium
```

Reports the strategy's self-play value, each player's best-response value and
gain over the game value, and exploitability (the average of the two gains).

Loaded files are checked. An unknown action or a negative probability is an
error. An infoset whose probabilities don't sum to 1 is renormalized with a
warning; for example, `{"p": 0.5, "b": 0}` is read as never betting. A
missing infoset is treated as uniform, also with a warning. A good way to build intuition:
save a solution, hand-edit the JSON to introduce a leak (for example, make
`"J:p"` never bet so player 1 never bluffs), and see who profits and how the
best response exploits it.

```sh
python -m cfr kuhn --variant cfr+ -n 2000 --save solved.json
$EDITOR solved.json
python -m cfr eval solved.json --show-br
```

### `play`: play against the solver

```sh
python -m cfr play [--load FILE] [--variant V] [-n ITER] [--seat 0|1] [--seed S]
```

Trains a bot (CFR+ with 2000 iterations by default; takes under a second) or
loads a saved one, then deals hands. You switch seats each hand unless you
pass `--seat`. Keys: `c`heck / `b`et, or `f`old / `c`all when facing a bet,
and `q` to quit. The bot's expected edge against a perfect opponent is zero;
against a human it profits from mistakes. Over a few hundred hands you
should hover around 0 if you play well.

## Using it as a library

```python
from cfr import CFRSolver, KuhnPoker, exploitability

game = KuhnPoker()
solver = CFRSolver(game, variant="cfr+")
solver.train(1000)
policy = solver.average_policy()          # {"K:": {"p": 0.33, "b": 0.67}, ...}
print(exploitability(game, policy))
```

To solve a new game, subclass `cfr.game.Game` (about ten methods; see the
docstrings) and hand it to `CFRSolver`. The solver itself knows nothing about
poker.

## Layout

```
cfr/
  regret_matching.py   the learning rule at the heart of CFR
  rps.py               Rock-Paper-Scissors: normal-form regret matching + extensive-form version
  game.py              abstract extensive-form game interface
  kuhn.py              Kuhn poker rules, infosets, closed-form equilibrium
  solver.py            CFR / chance-sampling MCCFR / CFR+, best response, exploitability
  __main__.py          command-line interface
tests/test_cfr.py      convergence tests and a brute-force check of the best-response code
THEORY.md              the write-up
```
