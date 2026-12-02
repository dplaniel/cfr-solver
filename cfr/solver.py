"""
Counterfactual Regret Minimization (CFR) for two-player zero-sum games.
======================================================================

This module is game-agnostic: it works on anything implementing
``cfr.game.Game``. It contains

* ``InfoSetNode``  -- the per-information-set bookkeeping (regrets, averages)
* ``CFRSolver``    -- the training loop, in three flavours:
      - "vanilla"          Zinkevich et al. (2007): full tree walk each iteration
      - "chance-sampling"  Monte Carlo CFR that samples the deal each iteration
      - "cfr+"             Tammelin (2014): regret flooring + linear averaging
* ``expected_values``, ``best_response``, ``exploitability`` -- tools to
  *measure* how close a strategy is to a Nash equilibrium.

Read this file top to bottom alongside THEORY.md section 4.

The 30-second version of CFR
----------------------------
Repeat T times:
  1. Every infoset I has a *current strategy* sigma_t(I), obtained by regret
     matching on I's cumulative regrets.
  2. Walk the game tree with everybody playing sigma_t. At each infoset I of
     player i, compute the value of each action a, and the value of the
     strategy as a whole, *as if player i had tried to reach I*
     ("counterfactual"): i.e. weighted by the probability that chance and the
     opponent bring us to I, but NOT by i's own probability of getting here.
  3. Add  (value of a) - (value of sigma_t)  to I's cumulative regret for a.
  4. Add sigma_t(I), weighted by i's own reach probability, to I's
     *strategy sum*.
Output the *average strategy* (normalized strategy sums). That -- not the
current strategy -- converges to a Nash equilibrium.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .game import CHANCE, Action, Game, State
from .regret_matching import normalize, regret_matching

# A policy maps infoset key -> {action: probability}. This plain-dict form is
# what gets printed, saved to JSON, evaluated by best_response, etc.
Policy = dict[str, dict[Action, float]]

VARIANTS = ("vanilla", "chance-sampling", "cfr+")


# ---------------------------------------------------------------------------
# Per-infoset storage
# ---------------------------------------------------------------------------

@dataclass
class InfoSetNode:
    """Everything CFR remembers about one information set.

    A key point for intuition: CFR stores data per *information set*, not per
    game state. Kuhn poker has 30 non-chance states but only 12 infosets.
    Real no-limit hold'em has ~10^160 states, which is why real solvers also
    *abstract* (merge similar infosets) before running CFR.
    """

    key: str
    player: int
    actions: tuple

    # R_T(I, a): sum over iterations of counterfactual regret. Drives the
    # current strategy via regret matching.
    regret_sum: list[float] = field(default_factory=list)

    # Sum over iterations of  (own reach prob) * sigma_t(I, a).
    # Normalizing this gives the AVERAGE strategy -- the solver's output.
    strategy_sum: list[float] = field(default_factory=list)

    # sigma_t(I): the strategy used during the current iteration. It is held
    # FIXED for the whole tree walk (see _commit for why).
    strategy: list[float] = field(default_factory=list)

    # Regret accumulated during the current iteration, not yet folded into
    # regret_sum. Buffering it matters for CFR+ (see _commit).
    pending_regret: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.actions)
        self.regret_sum = [0.0] * n
        self.strategy_sum = [0.0] * n
        self.pending_regret = [0.0] * n
        # Regret matching on all-zero regrets gives uniform: a fresh node
        # starts out playing every action equally often.
        self.strategy = [1.0 / n] * n

    def average_strategy(self) -> list[float]:
        return normalize(self.strategy_sum)


# ---------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------

class CFRSolver:
    """Runs CFR iterations on a ``Game`` and exposes the resulting policies.

    Parameters
    ----------
    game
        Any two-player zero-sum ``Game``.
    variant
        "vanilla", "chance-sampling" or "cfr+".
    alternating
        If True, each iteration does one tree walk *per player*, updating
        only that player's regrets, and the second walk already sees the
        first player's new strategy. If False ("simultaneous updates"), one
        walk updates both players. Alternating usually converges faster.
        Default (None): True for CFR+, which is defined with alternating
        updates and requires them; False for the other variants, matching
        the original papers.
    seed
        RNG seed (only chance-sampling uses randomness).
    """

    def __init__(
        self,
        game: Game,
        variant: str = "vanilla",
        alternating: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
        if alternating is None:
            alternating = variant == "cfr+"
        elif variant == "cfr+" and not alternating:
            raise ValueError("cfr+ requires alternating updates (pass alternating=True or None)")
        self.game = game
        self.variant = variant
        self.alternating = bool(alternating)
        self.rng = random.Random(seed)
        self.nodes: dict[str, InfoSetNode] = {}
        self.iteration = 0
        # Weight given to this iteration's contribution to the average
        # strategy: 1 for plain CFR (uniform average), t for CFR+ (linear
        # average: later, better strategies count more).
        self._avg_weight = 1.0

    # ---- public API ------------------------------------------------------

    def iterate(self) -> None:
        """Run one CFR iteration."""
        self.iteration += 1
        self._avg_weight = float(self.iteration) if self.variant == "cfr+" else 1.0

        root = self.game.initial_state()
        n = self.game.num_players

        if self.alternating:
            for player in range(n):
                self._traverse(root, [1.0] * n, 1.0, updating_player=player)
                self._commit(player)
        else:
            self._traverse(root, [1.0] * n, 1.0, updating_player=None)
            self._commit(None)

    def train(
        self,
        iterations: int,
        callback: Optional[Callable[["CFRSolver"], None]] = None,
        every: int = 0,
    ) -> None:
        """Run ``iterations`` iterations, calling ``callback(self)`` every
        ``every`` iterations (and after the last one) if given."""
        for _ in range(iterations):
            self.iterate()
            if callback and every and self.iteration % every == 0:
                callback(self)
        if callback and (not every or self.iteration % every != 0):
            callback(self)

    def average_policy(self) -> Policy:
        """The average strategy -- this is the approximate Nash equilibrium."""
        return {
            key: dict(zip(node.actions, node.average_strategy()))
            for key, node in self.nodes.items()
        }

    def current_policy(self) -> Policy:
        """The current (last-iterate) strategy sigma_T. Usually NOT an
        equilibrium -- in RPS it cycles forever. Useful for study."""
        return {
            key: dict(zip(node.actions, node.strategy))
            for key, node in self.nodes.items()
        }

    # ---- the tree walk -----------------------------------------------------

    def _get_node(self, state: State, player: int) -> InfoSetNode:
        key = self.game.infoset_key(state)
        node = self.nodes.get(key)
        if node is None:
            node = InfoSetNode(key, player, tuple(self.game.legal_actions(state)))
            self.nodes[key] = node
        return node

    def _traverse(
        self,
        state: State,
        reach: list[float],
        chance_reach: float,
        updating_player: Optional[int],
    ) -> list[float]:
        """Recursive CFR tree walk.

        Arguments
        ---------
        reach[p]
            pi_p(h): the probability that player p's own choices lead to this
            state (product of p's action probabilities along the path).
        chance_reach
            pi_c(h): the probability that chance's outcomes lead here.
            The probability of reaching h is  pi_c * pi_0 * pi_1.
        updating_player
            Whose regrets to update on this walk (None = both).

        Returns
        -------
        The expected payoff of each player from this state onward, assuming
        everybody plays the current strategy sigma_t. (Plain expected values,
        NOT weighted by the reach probability of this state.)
        """
        game = self.game

        # ---- terminal: just report the payoffs --------------------------
        if game.is_terminal(state):
            return list(game.returns(state))

        player = game.current_player(state)

        # ---- chance node -------------------------------------------------
        if player == CHANCE:
            outcomes = game.chance_outcomes(state)

            if self.variant == "chance-sampling":
                # Monte Carlo CFR, chance-sampling flavour: instead of
                # visiting every deal, sample ONE according to its
                # probability and walk only that subtree.
                #
                # Note we do NOT multiply chance_reach by the outcome's
                # probability. The proper estimator would multiply by p (the
                # chance probability) and divide by q (the probability we
                # sampled it with) -- and since we sample with q = p, they
                # cancel. Each sampled iteration's regret is then an
                # *unbiased estimate* of the vanilla regret. Iterations are
                # ~6x cheaper in Kuhn but noisier.
                actions = [a for a, _ in outcomes]
                weights = [p for _, p in outcomes]
                sampled = self.rng.choices(actions, weights)[0]
                return self._traverse(
                    game.next_state(state, sampled), reach, chance_reach, updating_player
                )

            # Vanilla / CFR+: enumerate every outcome, weight by probability.
            value = [0.0] * game.num_players
            for outcome, prob in outcomes:
                child = self._traverse(
                    game.next_state(state, outcome), reach, chance_reach * prob, updating_player
                )
                for p in range(game.num_players):
                    value[p] += prob * child[p]
            return value

        # ---- decision node -----------------------------------------------
        node = self._get_node(state, player)
        sigma = node.strategy  # sigma_t(I), fixed for this iteration

        # Recurse into each action. Only the acting player's reach changes:
        # choosing action a with probability sigma[a] multiplies *their*
        # reach by sigma[a].
        action_values: list[list[float]] = []
        node_value = [0.0] * game.num_players
        for i, action in enumerate(node.actions):
            child_reach = list(reach)
            child_reach[player] *= sigma[i]
            child_value = self._traverse(
                game.next_state(state, action), child_reach, chance_reach, updating_player
            )
            action_values.append(child_value)
            # v(sigma) = sum_a sigma(a) * v(a)
            for p in range(game.num_players):
                node_value[p] += sigma[i] * child_value[p]

        if updating_player is None or updating_player == player:
            # Counterfactual reach: probability that EVERYONE BUT the acting
            # player (chance + opponent) brings us here. We deliberately
            # exclude the player's own reach: the regret question is "had I
            # *tried* to get here and then played a, how much better off
            # would I be?" -- so my own past choices must not discount it.
            counterfactual_reach = chance_reach
            for p in range(game.num_players):
                if p != player:
                    counterfactual_reach *= reach[p]

            # Instantaneous counterfactual regret for each action:
            #   r(I, a) = cf_reach * ( v_player(a) - v_player(sigma) )
            # Summed over all states h in I (we visit each h separately and
            # accumulate) this is exactly Zinkevich's immediate
            # counterfactual regret.
            for i in range(len(node.actions)):
                node.pending_regret[i] += counterfactual_reach * (
                    action_values[i][player] - node_value[player]
                )

            # Average-strategy accumulation, weighted by the player's OWN
            # reach. Why own reach? If my early choices make it unlikely I
            # ever arrive at I, my strategy at I barely matters, and in the
            # equilibrium (which is defined over whole-game plans, i.e.
            # sequence form) it should barely count. This is the single most
            # common bug in hand-written CFR implementations.
            own_reach = reach[player]
            for i in range(len(node.actions)):
                node.strategy_sum[i] += self._avg_weight * own_reach * sigma[i]

        return node_value

    def _commit(self, player: Optional[int]) -> None:
        """End of a tree walk: fold this iteration's regrets into the
        cumulative regrets and compute next iteration's strategy.

        Why buffer regrets in ``pending_regret`` instead of updating
        ``regret_sum`` (and the strategy) in the middle of the walk?

        * An infoset contains several states (e.g. "K:p" is reached with the
          opponent holding J *or* Q). CFR's theory says ALL of them must be
          evaluated with the same sigma_t. If we re-ran regret matching after
          visiting the first state, the second would see a different
          strategy. (Some popular tutorial code does this; it still roughly
          works, but it is not CFR.)
        * CFR+ floors the *cumulative* regret at zero once per iteration:
          R+ <- max(R+ + r_t, 0). Flooring after each individual state would
          be a different (wrong) update.
        """
        for node in self.nodes.values():
            if player is not None and node.player != player:
                continue
            if self.variant == "cfr+":
                # Regret matching+: negative cumulative regret is clipped to
                # zero, so an action that was bad for a long time can come
                # back immediately when it becomes good, instead of first
                # having to "pay off" a huge negative balance.
                node.regret_sum = [
                    max(r + d, 0.0) for r, d in zip(node.regret_sum, node.pending_regret)
                ]
            else:
                node.regret_sum = [r + d for r, d in zip(node.regret_sum, node.pending_regret)]
            node.pending_regret = [0.0] * len(node.actions)
            node.strategy = regret_matching(node.regret_sum)


# ---------------------------------------------------------------------------
# Evaluating strategies
# ---------------------------------------------------------------------------
#
# CFR gives us *a* strategy. How good is it? In a two-player zero-sum game the
# gold-standard metric is exploitability: how much could a perfect opponent,
# who knows our strategy exactly, win against it? A Nash equilibrium has
# exploitability 0 -- nobody can do better against it than the game value.

def policy_probs(policy: Policy, key: str, actions: Sequence[Action]) -> list[float]:
    """Probabilities for ``actions`` at infoset ``key``.

    Infosets missing from the policy (never visited by the solver -- e.g.
    with chance sampling after very few iterations) default to uniform.
    """
    dist = policy.get(key)
    if dist is None:
        return [1.0 / len(actions)] * len(actions)
    return [dist.get(a, 0.0) for a in actions]


def expected_values(game: Game, policy: Policy, state: Optional[State] = None) -> list[float]:
    """Expected payoff of each player when everyone follows ``policy``."""
    if state is None:
        state = game.initial_state()
    if game.is_terminal(state):
        return list(game.returns(state))
    player = game.current_player(state)
    if player == CHANCE:
        pairs = game.chance_outcomes(state)
    else:
        actions = game.legal_actions(state)
        pairs = zip(actions, policy_probs(policy, game.infoset_key(state), actions))
    total = [0.0] * game.num_players
    for action, prob in pairs:
        if prob == 0.0:
            continue
        child = expected_values(game, policy, game.next_state(state, action))
        for p in range(game.num_players):
            total[p] += prob * child[p]
    return total


def best_response(game: Game, policy: Policy, br_player: int) -> tuple[float, Policy]:
    """Compute a best response for ``br_player`` against everyone else
    playing ``policy``.

    Returns (value of the best response for br_player, the BR policy).

    The subtlety: the best responder must pick ONE action per *infoset*, not
    per state -- they don't see the opponent's cards either. So at infoset I
    we choose

        argmax_a  sum_{h in I}  P(chance & opponent reach h) * value(h + a)

    i.e. we weight each state in I by how likely it is *given what the
    opponent's strategy reveals* -- this weighting is exactly Bayesian
    updating of beliefs about the hidden cards. (Real poker solvers call the
    vector of these weights the opponent's "range".)

    value(h + a) itself depends on br_player's choices at LATER infosets, so
    we resolve choices lazily with memoization; perfect recall guarantees the
    recursion only ever looks deeper into the tree, so it terminates.
    """

    # Step 1: walk the whole tree once, recording for every infoset of the
    # best responder which states belong to it and their "counterfactual
    # weight" = chance reach * opponent reach.
    infoset_states: dict[str, list[tuple[State, float]]] = {}

    def collect(state: State, weight: float) -> None:
        if game.is_terminal(state):
            return
        player = game.current_player(state)
        if player == CHANCE:
            for outcome, prob in game.chance_outcomes(state):
                collect(game.next_state(state, outcome), weight * prob)
        elif player == br_player:
            infoset_states.setdefault(game.infoset_key(state), []).append((state, weight))
            # The best responder's own choices don't change the weight: we
            # explore every action because we don't know yet which is best.
            for action in game.legal_actions(state):
                collect(game.next_state(state, action), weight)
        else:
            actions = game.legal_actions(state)
            probs = policy_probs(policy, game.infoset_key(state), actions)
            for action, prob in zip(actions, probs):
                collect(game.next_state(state, action), weight * prob)

    collect(game.initial_state(), 1.0)

    # Step 2: values and choices, memoized.
    value_cache: dict[State, float] = {}
    choice_cache: dict[str, Action] = {}

    def best_action(key: str) -> Action:
        if key not in choice_cache:
            states = infoset_states[key]
            actions = game.legal_actions(states[0][0])
            best, best_val = None, float("-inf")
            for action in actions:
                v = sum(w * value(game.next_state(s, action)) for s, w in states)
                if v > best_val + 1e-12:  # tie-break toward the first action
                    best, best_val = action, v
            choice_cache[key] = best
        return choice_cache[key]

    def value(state: State) -> float:
        if state in value_cache:
            return value_cache[state]
        if game.is_terminal(state):
            v = game.returns(state)[br_player]
        else:
            player = game.current_player(state)
            if player == CHANCE:
                v = sum(p * value(game.next_state(state, o)) for o, p in game.chance_outcomes(state))
            elif player == br_player:
                v = value(game.next_state(state, best_action(game.infoset_key(state))))
            else:
                actions = game.legal_actions(state)
                probs = policy_probs(policy, game.infoset_key(state), actions)
                v = sum(p * value(game.next_state(state, a)) for a, p in zip(actions, probs) if p > 0)
        value_cache[state] = v
        return v

    br_value = value(game.initial_state())

    # Make sure every infoset has a recorded choice (some may be unreachable
    # under the BR itself, but are still part of a complete strategy).
    for key in infoset_states:
        best_action(key)
    br_policy: Policy = {}
    for key, action in choice_cache.items():
        actions = game.legal_actions(infoset_states[key][0][0])
        br_policy[key] = {a: (1.0 if a == action else 0.0) for a in actions}
    return br_value, br_policy


def nash_conv(game: Game, policy: Policy, values: Optional[Sequence[float]] = None) -> float:
    """Sum over players of how much each could gain by deviating to a best
    response. Zero exactly at a Nash equilibrium.

    Pass ``values`` if you already computed ``expected_values(game, policy)``;
    otherwise it is computed here (one extra walk of the tree).
    """
    if values is None:
        values = expected_values(game, policy)
    return sum(
        best_response(game, policy, p)[0] - values[p] for p in range(game.num_players)
    )


def exploitability(game: Game, policy: Policy, values: Optional[Sequence[float]] = None) -> float:
    """NashConv / 2 -- for a two-player zero-sum game, the average amount a
    best-responding opponent wins *above the game value*. Measured in the
    game's payoff units (chips, for Kuhn poker).

    (Why "above the game value" when NashConv subtracts the profile's own
    values u_i? In a zero-sum game u_0 + u_1 = 0 = v + (-v), so subtracting
    either pair from the best-response values gives the same sum.)
    """
    return nash_conv(game, policy, values) / game.num_players
