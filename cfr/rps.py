"""
Rock-Paper-Scissors: regret matching in its purest form.
========================================================

RPS is a *normal-form* (one-shot, simultaneous-move) game. There is no tree,
no hidden cards, just one decision per player. That makes it the perfect
place to watch regret matching work before adding the "counterfactual" part.

With only one information set per player, CFR *is* regret matching: the
counterfactual regret at the root is just the ordinary regret. This module
shows that twice:

1. ``RegretMatchingLearner`` + ``self_play`` / ``train_vs_fixed`` -- regret
   matching written directly on the payoff matrix. Read this first.
2. ``RPSGame`` -- RPS written as a tiny extensive-form game (P0 moves, then
   P1 moves *without seeing* P0's move) so the generic CFR solver in
   ``solver.py`` can solve it. Same answer, via the general machinery.

Payoff matrices
---------------
``matrix[i][j]`` is the payoff to the ROW player (player 0) when P0 plays i
and P1 plays j. P1 receives the negative (zero-sum).

The "biased" variant doubles the payoff when Rock beats Scissors. Guess the
equilibrium before you run it! (Hint: it is not "play more Rock".)
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from .game import Game
from .regret_matching import normalize, regret_matching

ACTIONS = ("Rock", "Paper", "Scissors")

STANDARD_PAYOFFS = (
    #  R   P   S      <- P1's action
    (0, -1, 1),   # R
    (1, 0, -1),   # P   <- P0's action
    (-1, 1, 0),   # S
)

BIASED_PAYOFFS = (
    (0, -1, 2),   # Rock beats Scissors for +2
    (1, 0, -1),
    (-2, 1, 0),
)

# Known equilibria, for reference output and tests.
KNOWN_NASH = {
    "standard": (1 / 3, 1 / 3, 1 / 3),
    "biased": (1 / 4, 1 / 2, 1 / 4),
}

Matrix = Sequence[Sequence[float]]


# ---------------------------------------------------------------------------
# Payoff helpers
# ---------------------------------------------------------------------------

def action_values(matrix: Matrix, player: int, opponent_strategy: Sequence[float]) -> list[float]:
    """Expected payoff of each of ``player``'s pure actions against a mixed
    opponent strategy: the vector  u(a, sigma_opp)  for every a."""
    n = len(matrix)
    if player == 0:
        # Row player: average across the row, weighted by P1's mix.
        return [sum(matrix[i][j] * opponent_strategy[j] for j in range(n)) for i in range(n)]
    # Column player: average down the column, weighted by P0's mix, negated.
    return [-sum(matrix[i][j] * opponent_strategy[i] for i in range(n)) for j in range(n)]


def exploitability(matrix: Matrix, s0: Sequence[float], s1: Sequence[float]) -> float:
    """(best-response value vs s1 for P0  +  best-response value vs s0 for P1) / 2.

    At a Nash equilibrium neither player can gain by deviating, and this is 0.
    """
    br0 = max(action_values(matrix, 0, s1))
    br1 = max(action_values(matrix, 1, s0))
    return (br0 + br1) / 2.0


# ---------------------------------------------------------------------------
# Regret matching on the normal form
# ---------------------------------------------------------------------------

class RegretMatchingLearner:
    """One player who learns by regret matching.

    This is an InfoSetNode (see solver.py) stripped to its essentials: with
    one decision, there is one "infoset", and no reach probabilities.
    """

    def __init__(self, num_actions: int = 3) -> None:
        self.regret_sum = [0.0] * num_actions
        self.strategy_sum = [0.0] * num_actions

    def strategy(self) -> list[float]:
        """Current strategy sigma_t: regret matching on cumulative regret."""
        return regret_matching(self.regret_sum)

    def average_strategy(self) -> list[float]:
        """Average of sigma_1..sigma_T -- the thing that converges to Nash."""
        return normalize(self.strategy_sum)

    def update(self, sigma: Sequence[float], values: Sequence[float], baseline: float) -> None:
        """Record one round.

        values[a]  what action a would have earned this round
        baseline   what we actually earned (in expectation, or as sampled)
        """
        for a in range(len(values)):
            # Regret: "how much more would I have won by playing a?"
            self.regret_sum[a] += values[a] - baseline
            # Accumulate the strategy we used, to form the average later.
            self.strategy_sum[a] += sigma[a]


def self_play(
    matrix: Matrix = STANDARD_PAYOFFS,
    iterations: int = 10_000,
    mode: str = "expected",
    seed: Optional[int] = 0,
    init_regret_scale: float = 1.0,
    log_every: int = 0,
    log=print,
) -> tuple[RegretMatchingLearner, RegretMatchingLearner, list[tuple[int, float, list[float], list[float]]]]:
    """Two regret-matching players learn by playing each other.

    mode = "expected"
        Each round, each player computes the EXACT expected value of every
        action against the opponent's current mixed strategy. Deterministic.
        (This is what CFR does: full-width evaluation.)

    mode = "sampled"
        Each round both players *sample* an action from their strategy and
        regrets are computed against the opponent's realized action: "I
        played Rock, they played Paper; Scissors would have won +1, Paper
        would have tied 0, Rock lost -1." This is how you'd learn by actually
        playing, and is the RPS ancestor of Monte Carlo CFR.

    init_regret_scale
        In "expected" mode with the standard matrix, starting from zero regret
        means starting at uniform -- which IS the equilibrium, so nothing ever
        moves. To see the dynamics, we seed the cumulative regrets with random
        values of this magnitude. Set it to 0 to watch the fixed point.

    Returns the two learners and a trace of
    (iteration, exploitability of average, P0 current strategy, P0 average).
    """
    rng = random.Random(seed)
    n = len(matrix)
    p0, p1 = RegretMatchingLearner(n), RegretMatchingLearner(n)
    if mode == "expected" and init_regret_scale:
        for learner in (p0, p1):
            learner.regret_sum = [rng.uniform(0, init_regret_scale) for _ in range(n)]

    trace = []
    for t in range(1, iterations + 1):
        # Both players commit to this round's strategy simultaneously.
        s0, s1 = p0.strategy(), p1.strategy()

        if mode == "expected":
            v0 = action_values(matrix, 0, s1)
            v1 = action_values(matrix, 1, s0)
            # Baseline = expected value of our own mixed strategy.
            base0 = sum(s * v for s, v in zip(s0, v0))
            base1 = sum(s * v for s, v in zip(s1, v1))
        elif mode == "sampled":
            a0 = rng.choices(range(n), s0)[0]
            a1 = rng.choices(range(n), s1)[0]
            # Counterfactual payoffs against the opponent's ACTUAL action.
            v0 = [matrix[i][a1] for i in range(n)]
            v1 = [-matrix[a0][j] for j in range(n)]
            # Baseline = what we actually got with the action we played.
            base0, base1 = v0[a0], v1[a1]
        else:
            raise ValueError(f"unknown mode {mode!r}")

        p0.update(s0, v0, base0)
        p1.update(s1, v1, base1)

        if log_every and (t % log_every == 0 or t == iterations):
            avg0, avg1 = p0.average_strategy(), p1.average_strategy()
            expl = exploitability(matrix, avg0, avg1)
            trace.append((t, expl, s0, avg0))
            if log:
                log(
                    f"{t:>9}  expl={expl:9.6f}   current P0={_fmt(s0)}   average P0={_fmt(avg0)}"
                )
    return p0, p1, trace


def train_vs_fixed(
    opponent: Sequence[float],
    matrix: Matrix = STANDARD_PAYOFFS,
    iterations: int = 10_000,
    log_every: int = 0,
    log=print,
) -> RegretMatchingLearner:
    """Regret matching against an opponent who never adapts.

    The learner's average strategy converges to a *best response* -- usually
    a pure strategy that exploits the opponent's bias. This is the
    "exploitative" mode; self_play is the "equilibrium" mode. Poker solvers
    are about the latter, but seeing the former makes the contrast vivid.
    """
    n = len(matrix)
    learner = RegretMatchingLearner(n)
    values = action_values(matrix, 0, opponent)  # constant: the opponent is fixed
    for t in range(1, iterations + 1):
        sigma = learner.strategy()
        baseline = sum(s * v for s, v in zip(sigma, values))
        learner.update(sigma, values, baseline)
        if log_every and log and (t % log_every == 0 or t == iterations):
            avg = learner.average_strategy()
            ev = sum(s * v for s, v in zip(avg, values))
            log(f"{t:>9}  current={_fmt(sigma)}   average={_fmt(avg)}   EV of average={ev:+.4f}")
    return learner


def _fmt(strategy: Sequence[float]) -> str:
    return "(" + " ".join(f"{p:.3f}" for p in strategy) + ")"


# ---------------------------------------------------------------------------
# RPS as an extensive-form game, for the generic solver
# ---------------------------------------------------------------------------

class RPSGame(Game):
    """Simultaneous moves modelled as sequential moves with hidden info.

    P0 picks first. P1 then picks *without seeing* P0's choice: all three of
    P1's states share the single infoset key "P1". That single line of
    ``infoset_key`` turns a sequential game into a simultaneous one -- a
    nice demonstration that information sets, not move order, define what a
    player knows.
    """

    name = "rps"

    def __init__(self, matrix: Matrix = STANDARD_PAYOFFS) -> None:
        self.matrix = matrix

    def initial_state(self) -> tuple:
        return ()

    def is_terminal(self, state: tuple) -> bool:
        return len(state) == 2

    def returns(self, state: tuple) -> tuple[float, float]:
        u = float(self.matrix[state[0]][state[1]])
        return (u, -u)

    def current_player(self, state: tuple) -> int:
        return len(state)

    def legal_actions(self, state: tuple) -> Sequence[int]:
        # Sized from the matrix, so any square zero-sum matrix game works
        # (e.g. 2x2 Matching Pennies), not just 3x3 RPS.
        return tuple(range(len(self.matrix)))

    def chance_outcomes(self, state: tuple):
        raise AssertionError("RPS has no chance nodes")

    def next_state(self, state: tuple, action: int) -> tuple:
        return state + (action,)

    def infoset_key(self, state: tuple) -> str:
        return "P0" if len(state) == 0 else "P1"  # P1 never sees state[0]

    def action_name(self, infoset_key: str, action: int) -> str:
        return ACTIONS[action] if len(self.matrix) == len(ACTIONS) else f"action {action}"

    def describe_infoset(self, infoset_key: str) -> str:
        return {"P0": "Player 0", "P1": "Player 1 (blind to P0)"}[infoset_key]

