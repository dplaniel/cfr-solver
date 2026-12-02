# Counterfactual Regret Minimization: Theory and Implementation

This is the companion write-up to the code in `cfr/`. It goes from "what is
an equilibrium?" to "how do real poker solvers work?", using the two toy
games in this repo as running examples. Every important idea points at the
line of code that implements it.

Suggested way to study: read a section here, then the matching file, then run
the matching command from the README and look at the numbers.

| Section | Code to read alongside | Command to run |
|---|---|---|
| 1. What are we solving? | `solver.py` (bottom: `exploitability`) | `python -m cfr eval --alpha 0` |
| 2. Regret matching | `regret_matching.py`, `rps.py` | `python -m cfr rps` |
| 3. Extensive-form games | `game.py`, `kuhn.py` | — |
| 4. CFR | `solver.py` (`_traverse`, `_commit`) | `python -m cfr kuhn` |
| 5. Kuhn poker, solved | `kuhn.py` | `python -m cfr kuhn --show-br` |
| 6. Variants | `solver.py` (`variant=`) | `python -m cfr compare` |
| 7. From toys to real poker solvers | — | — |

---

## 1. What are we solving?

### 1.1 Two-player zero-sum games and Nash equilibrium

Both games here are **two-player zero-sum**: whatever one player wins, the
other loses. A **strategy** for player $i$, written $\sigma_i$, says how to act
in every situation, possibly at random. A **strategy profile**
$\sigma = (\sigma_0, \sigma_1)$ gives both players' strategies, and $u_i(\sigma)$
is player $i$'s expected payoff when both follow it.

A **best response** to the opponent's strategy $\sigma_{-i}$ is a strategy that
maximizes your payoff against it:

$$ \mathrm{BR}_i(\sigma_{-i}) = \max_{\sigma_i'} u_i(\sigma_i', \sigma_{-i}). $$

A **Nash equilibrium** is a profile where each player is already best
responding: nobody gains by switching unilaterally.

Von Neumann's minimax theorem says every finite two-player zero-sum game has
a **value** $v$. Player 0 has a strategy that guarantees at least $v$ in
expectation against *anything*, and player 1 has one that guarantees at least
$-v$. Equilibrium strategies are exactly these guaranteeing strategies. That
is why poker AIs aim for equilibrium. An equilibrium strategy doesn't try to
read you, and it cannot be beaten in expectation. In poker it usually also
*wins* against weak opponents, because their mistakes (calling with hands
that can't win, never bluffing) cost them. In RPS it only breaks even, since
every strategy scores exactly 0 against uniform play.

* Rock-Paper-Scissors has value 0. The equilibrium plays each move 1/3.
* Kuhn poker has value $-1/18$ for the first player. Acting first is a
  disadvantage of about 0.056 chips per hand.

### 1.2 Measuring "how close to equilibrium": exploitability

A solver produces an *approximate* equilibrium. We need a number that says
how approximate. For a profile $\sigma$:

$$
\text{NashConv}(\sigma) = \sum_i \Big[ \mathrm{BR}_i(\sigma_{-i}) - u_i(\sigma) \Big],
\qquad
\text{exploitability}(\sigma) = \tfrac{1}{2}\,\text{NashConv}(\sigma).
$$

In a zero-sum game $u_0 + u_1 = 0$, so NashConv is simply
$\mathrm{BR}_0(\sigma_1) + \mathrm{BR}_1(\sigma_0)$. Each term is at least the
game value for that player, and the sum is 0 exactly at equilibrium.
Exploitability is measured in payoff units (chips per hand for Kuhn), and it
has a concrete meaning: it is the average, over the two seats, of how much a
perfect opponent who knows your strategy wins above the game value.

**Code:** `solver.exploitability`, `solver.nash_conv`, `rps.exploitability`.

Try it: `python -m cfr eval --alpha 0.1` prints an exploitability of exactly 0
for the textbook equilibrium. Section 5.4 shows what happens when you break it.

### 1.3 Why not just solve a linear program?

You can. Small zero-sum games are solved exactly by linear programming, and
for extensive-form games the *sequence-form LP* (Koller, Megiddo and von
Stengel, 1994) does it in size linear in the game tree. The trouble is scale.
LP solvers need memory far beyond the tree itself, and they return nothing
useful until they finish. CFR has three practical advantages:

* It needs memory only proportional to the number of (infoset, action) pairs.
* It is *anytime*: you can stop after any iteration and use the current
  average strategy.
* It accepts sampling, abstraction and neural approximation naturally.

---

## 2. Regret matching on a one-shot game (Rock-Paper-Scissors)

### 2.1 Regret

Suppose a player plays the game repeatedly, using strategy $\sigma_i^t$ in
round $t$. The **regret** for not having always played action $a$ is

$$
R_i^T(a) = \sum_{t=1}^{T} \Big[ u_i(a, \sigma_{-i}^t) - u_i(\sigma_i^t, \sigma_{-i}^t) \Big].
$$

In words, it is how much more you'd have won by playing $a$ every round, with
the opponent's play held as it actually was. The player's overall regret is
$R_i^T = \max_a R_i^T(a)$.

### 2.2 The regret-matching rule

Hart and Mas-Colell (2000) proposed the following rule:

$$
\sigma_i^{T+1}(a) =
\begin{cases}
\dfrac{R_i^{T,+}(a)}{\sum_b R_i^{T,+}(b)} & \text{if the denominator} > 0\\[2ex]
\dfrac{1}{|A|} & \text{otherwise}
\end{cases}
\qquad\text{where } x^+ = \max(x, 0).
$$

**Code:** `regret_matching.regret_matching`. It is about ten lines and it is
the engine of everything else.

**The guarantee.** Regret matching is *no-regret*: whatever the opponent does,

$$
\frac{R_i^T}{T} \le \frac{\Delta \sqrt{|A|}}{\sqrt{T}} \xrightarrow{T\to\infty} 0,
$$

where $\Delta$ is the range of payoffs. Average regret vanishes like
$1/\sqrt{T}$.

### 2.3 From "no regret" to "Nash equilibrium" (the folk theorem)

This short argument explains why CFR works at all.

Suppose both players have average regret at most $\varepsilon$. Let
$\bar\sigma_i = \frac1T \sum_t \sigma_i^t$ be their **average** strategies, and
let $\bar u = \frac1T \sum_t u_0(\sigma^t)$ be player 0's average payoff over
the rounds. For player 0 and any action $a$:

$$
\frac1T \sum_t u_0(a, \sigma_1^t) \;-\; \bar u \;\le\; \varepsilon .
$$

Payoff is *linear* in the opponent's mixed strategy, so the left sum equals
$u_0(a, \bar\sigma_1)$. Taking the max over $a$ gives
$\mathrm{BR}_0(\bar\sigma_1) \le \bar u + \varepsilon$. The same argument for
player 1, whose payoff is $-u_0$, gives
$\mathrm{BR}_1(\bar\sigma_0) \le -\bar u + \varepsilon$. Adding the two:

$$
\text{NashConv}(\bar\sigma) = \mathrm{BR}_0(\bar\sigma_1) + \mathrm{BR}_1(\bar\sigma_0) \le 2\varepsilon .
$$

So the profile of **average** strategies is an $\varepsilon$-equilibrium,
i.e. its exploitability is at most $\varepsilon$. Two things to take away:

1. **The output is the average strategy, not the latest one.** Section 2.4
   shows that the latest one can be far from equilibrium.
2. The proof uses linearity of payoff in the *averaged* object. In a one-shot
   game a plain average works. In a game tree the average has to be taken in
   the right representation, which is why CFR weights its average by reach
   probability (section 4.4).

### 2.4 Watching it happen: the current strategy cycles, the average converges

```
$ python -m cfr rps
     1000  expl= 0.032122   current P0=(0.000 1.000 0.000)   average P0=(0.315 0.344 0.341)
     2000  expl= 0.020923   current P0=(0.000 0.000 1.000)   average P0=(0.344 0.325 0.331)
     3000  expl= 0.018338   current P0=(1.000 0.000 0.000)   average P0=(0.338 0.338 0.323)
     ...
    10000  expl= 0.010106   current P0=(0.000 0.000 1.000)   average P0=(0.336 0.328 0.336)
```

The *current* strategy keeps jumping between pure Paper, pure Scissors and
pure Rock. Each player keeps chasing the other's last move: if you've been
playing a lot of Rock, my Paper regret grows, so I switch to Paper; then your
Scissors regret grows; and so on round the cycle. The *average* of this
cycling sits close to (1/3, 1/3, 1/3), and its exploitability falls steadily.
This is the most important picture to keep in mind for CFR on poker too.

(Because uniform play is itself the equilibrium, starting from zero regrets
would leave both players at uniform forever. `--init-regret 0` demonstrates
this. By default the code seeds small random regrets so the dynamics are
visible.)

### 2.5 Exploiting a fixed opponent vs. finding equilibrium

```
$ python -m cfr rps --opponent 0.4,0.3,0.3
```

Against an opponent who never adapts and overplays Rock, regret matching
converges to the pure best response, which is always Paper (+0.1 per round).
This is *exploitative* play. It wins the most against that opponent, but
always-Paper is itself maximally exploitable. Self-play instead drives both
sides to the *equilibrium*. Poker solvers do self-play. When people talk
about "exploitative adjustments" off a solver baseline, they mean the
`--opponent` mode.

### 2.6 A less obvious equilibrium: biased RPS and the indifference principle

`--matrix biased` makes Rock-beats-Scissors pay 2 instead of 1:

$$
A = \begin{pmatrix} 0 & -1 & 2 \\ 1 & 0 & -1 \\ -2 & 1 & 0 \end{pmatrix}
\quad(\text{rows: P0 plays R, P, S; columns: P1 plays R, P, S}).
$$

The equilibrium is **(1/4, 1/2, 1/4)**. Making Rock more rewarding makes
*Paper* the most played move. Here is why. In a fully mixed equilibrium every
action you play must earn the same against the opponent's mix; if one earned
more, you'd play only that one. This is the **indifference principle**. If
the opponent plays $(r, p, s)$:

$$
u(R) = -p + 2s, \quad u(P) = r - s, \quad u(S) = -2r + p .
$$

Setting all three equal (each must be 0, the game value) gives $r = s$ and
$p = 2s$, so $(1/4, 1/2, 1/4)$. Rock being stronger means the opponent must
guard against it with more Paper. Run `python -m cfr rps --matrix biased` and
regret matching finds this without being told. The same principle explains
every mixed frequency in Kuhn poker (section 5.3).

### 2.7 Expected vs. sampled updates

`--mode expected` computes the exact value of each action against the
opponent's full mixed strategy. That is what CFR does ("full-width"
evaluation). `--mode sampled` has each player actually throw a move and
computes regret against the opponent's *realized* move ("I threw Rock, they
threw Paper; Scissors would have won"). The sampled regrets are unbiased
estimates of the expected ones, so the method still converges, just more
noisily. This is the seed of Monte Carlo CFR (section 6.3).

---

## 3. Games with sequence and hidden information (extensive form)

### 3.1 Vocabulary

Poker is played over time with private cards. The standard model is the
**extensive-form game**:

* **Histories** $h \in H$: sequences of actions from the start, *including*
  chance's actions (the deal). $Z \subset H$ are the **terminal histories**.
* A **player function** $P(h)$ says who acts at $h$: player 0, player 1, or
  **chance** $c$, which plays a fixed known distribution $\sigma_c$.
* **Utilities** $u_i(z)$ at terminal histories.
* **Information sets** $I \in \mathcal{I}_i$ partition player $i$'s histories
  into groups $i$ cannot tell apart. Actions $A(I)$ must be the same for all
  $h \in I$.
* **Perfect recall**: players never forget their own past actions or what
  they knew. Poker has it, and CFR's guarantees assume it.
* A **behavioral strategy** $\sigma_i$ gives a distribution $\sigma_i(I)$ over
  $A(I)$ for every $I \in \mathcal{I}_i$. A strategy can depend on the
  infoset, never on the hidden history.

**Code:** `game.Game` is exactly this list. `infoset_key` is where hidden
information is defined. In Kuhn it is `f"{my_card}:{history}"`, which leaves
out the opponent's card. In `rps.RPSGame` the second player's key is the
constant `"P1"`, which turns a sequential game into a simultaneous one. Move
order doesn't determine what a player knows; information sets do.

### 3.2 Reach probabilities

The probability of reaching history $h$ when everyone plays $\sigma$ is the
product of the probabilities of every action along the path. Grouping those
factors by who chose them:

$$
\pi^\sigma(h) = \pi_c(h)\;\pi_0^\sigma(h)\;\pi_1^\sigma(h).
$$

$\pi_i^\sigma(h)$ is **player $i$'s own contribution**. $\pi_{-i}^\sigma(h)$
is **everyone else's**, including chance. That split is what makes CFR
"counterfactual".

**Code:** in `CFRSolver._traverse`, `reach[p]` is $\pi_p$ and `chance_reach`
is $\pi_c$. Taking action $a$ multiplies only the acting player's entry:
`child_reach[player] *= sigma[i]`.

### 3.3 Why the obvious approaches fail

* **Convert to a one-shot game and run regret matching on that.** A pure
  strategy must specify an action at every infoset, so there are
  $\prod_I |A(I)|$ of them. That is $2^6 = 64$ per player in Kuhn
  (`tests/test_cfr.py` enumerates them to check the best-response code),
  and astronomically many in real poker.
* **Backward induction (minimax), as in chess.** With hidden information, the
  right play in one subtree depends on strategy choices in *other* subtrees.
  In Kuhn, whether player 1 should call a bet with the Queen depends on how
  often player 0 bets with the Jack, and that decision lives at a different
  node ("J:"). You can't solve the "Q:b" subtree on its own; its value depends
  on the beliefs that player 0's whole strategy induces.

CFR does local regret matching at each infoset, like 3.3's second idea, but
it chooses what to feed each local learner so that the local learners
together minimize the global regret, like the first idea.

---

## 4. Counterfactual Regret Minimization

### 4.1 Counterfactual value

The **counterfactual value** of infoset $I$ for player $i = P(I)$ under
profile $\sigma$ is

$$
v_i(\sigma, I) = \sum_{h \in I} \pi_{-i}^\sigma(h) \sum_{z \in Z,\; z \sqsupseteq h} \pi^\sigma(h, z)\, u_i(z),
$$

where $\pi^\sigma(h, z)$ is the probability of going from $h$ to $z$. The
action value $v_i(\sigma, I, a)$ is the same quantity when $i$ plays $a$ at
$I$ and follows $\sigma$ afterwards.

*Why "counterfactual"?* Each history is weighted by $\pi_{-i}$, the
probability that chance and the opponent bring us there, **not** by $\pi_i$.
The value is computed *as if player $i$ had played to reach $I$*, even if
$\sigma_i$ actually makes $I$ unlikely. This matters. If you rarely reach $I$,
you still need to know what to do there. And how often you reach $I$ is
handled by regret at your *earlier* infosets; counting it again here would
double-count.

*What it means.* Under perfect recall, $\pi_i(h)$ is the same for every $h$ in
$I$, so it cancels from Bayes' rule. Your posterior belief that you are at
$h$, given that you are at $I$, is

$$
P(h \mid I) = \frac{\pi_{-i}(h)}{\sum_{h' \in I} \pi_{-i}(h')}.
$$

So $v_i(\sigma, I)$ is (probability others lead to $I$) × (your expected
payoff at $I$ under correct Bayesian beliefs about the hidden cards). The
weights $\pi_{-i}(h)$ for $h \in I$ are what poker players call the
**opponent's range**.

### 4.2 Counterfactual regret and the key theorem

The **immediate counterfactual regret** at $I$ is

$$
R_{i,\text{imm}}^T(I, a) = \sum_{t=1}^T \Big[ v_i(\sigma^t, I, a) - v_i(\sigma^t, I) \Big].
$$

**Theorem (Zinkevich, Johanson, Bowling and Piccione, 2007).** Player $i$'s
overall regret, measured over whole-game strategies, is at most the sum of
the positive immediate counterfactual regrets:

$$
R_i^T \le \sum_{I \in \mathcal{I}_i} \max_a R_{i,\text{imm}}^{T,+}(I, a).
$$

*Intuition.* Take any alternative whole-game strategy. The gain from
switching to it splits, infoset by infoset, into "the gain from changing the
action at $I$, assuming you play as before afterwards", weighted by how likely
others are to bring you to $I$. Summed over infosets, those local gains
bound the total.

**Consequence.** Run an independent regret-matching learner at every
infoset, fed with counterfactual values. Each local regret then grows like
$\sqrt{T}$, so

$$
\frac{R_i^T}{T} \le \frac{\Delta\, |\mathcal{I}_i| \sqrt{|A_{\max}|}}{\sqrt{T}} \to 0,
$$

and by the folk theorem (2.3) the average strategy profile converges to a
Nash equilibrium. That is the whole algorithm.

### 4.3 The algorithm

```
for t = 1 .. T:
    for each player i (alternating) or both at once (simultaneous):
        walk the tree from the root with reach = (1, 1), chance_reach = 1:

        WALK(h, reach, chance_reach):
            if h is terminal:      return u(h)
            if h is chance:        return  Σ_o p(o) · WALK(h·o, reach, chance_reach·p(o))
            I  = infoset(h);  p = player(h);  σ = σ_t(I)
            for each action a:
                v[a] = WALK(h·a, reach with reach[p] *= σ(a), chance_reach)
            v_σ = Σ_a σ(a) · v[a]
            if p is being updated:
                cf = chance_reach · Π_{q≠p} reach[q]          # π_{-p}(h)
                pending_regret[I][a] += cf · (v[a][p] − v_σ[p])
                strategy_sum[I][a]   += reach[p] · σ(a)        # own reach!
            return v_σ

        for each infoset I of the updated player(s):
            regret_sum[I] += pending_regret[I];  pending_regret[I] = 0
            σ_{t+1}(I) = RegretMatching(regret_sum[I])

output: average strategy  σ̄(I) = normalize(strategy_sum[I])
```

The walk returns plain expected values $v(h)$ (not reach-weighted).
Multiplying by `cf` at the infoset turns them into counterfactual values, and
summing over every $h \in I$ visited during the walk gives exactly
$v_i(\sigma^t, I, a) - v_i(\sigma^t, I)$.

**Code:** `CFRSolver._traverse` follows this pseudocode line by line, and
`CFRSolver._commit` is the last loop.

### 4.4 Why the average strategy is weighted by own reach

$$
\bar\sigma_i^T(I)(a) = \frac{\sum_t \pi_i^{\sigma^t}(I)\, \sigma_i^t(I)(a)}{\sum_t \pi_i^{\sigma^t}(I)}.
$$

The folk theorem needs payoffs to be linear in the averaged object.
Behavioral strategies, meaning per-infoset probabilities, are not: the
probability of a path is a *product* of them. The linear representation is
the **sequence form**, also called the realization plan: the probability
$\pi_i(I) \cdot \sigma_i(I)(a)$ that $i$'s own choices produce the sequence
"reach $I$, then play $a$". Averaging realization plans and converting back
to a behavioral strategy gives the formula above.

An example of why it matters. Suppose in early iterations you almost never
reach $I$ but play $a$ there, and in later iterations you reach $I$ often
and play $b$. The equilibrium should mostly say $b$, because $b$ is what you
did when it mattered. An unweighted average would say half and half.
Leaving out this weighting is a classic CFR bug.

**Code:** `node.strategy_sum[i] += self._avg_weight * own_reach * sigma[i]`.

### 4.5 Implementation details that are easy to get wrong

These are all handled in `solver.py` and commented there.

1. **Freeze $\sigma^t$ for the whole iteration.** An infoset contains several
   histories. "K:p" is visited once with the opponent holding J and once
   with Q. Both visits must use the same strategy. Some well-known tutorial
   code re-runs regret matching on every visit, so the second visit sees
   regrets already updated by the first. It still roughly works, but it is
   not CFR. Here regrets go into `pending_regret` and are only committed,
   with the new strategy computed, after the walk.
2. **Counterfactual reach excludes your own reach, and the strategy sum uses
   only your own reach.** These are mirror images, and mixing them up breaks
   convergence silently.
3. **Regret-sum vs. strategy-sum timing in alternating updates.** With
   alternating updates, player 1's walk in iteration $t$ already sees player
   0's new strategy $\sigma_0^{t+1}$. That is intended.
4. **Unvisited infosets.** With sampling, an infoset may not have been
   visited yet. The policy-evaluation helpers treat it as uniform
   (`policy_probs`).
5. **Pruning (not implemented, for clarity).** If $\pi_{-i}(h) = 0$, no regret
   below $h$ changes for player $i$, so that subtree can be skipped when
   updating $i$. Large solvers rely heavily on this, including in the
   stronger form of *regret-based pruning*.

### 4.6 Cost

One vanilla iteration visits every history once (or once per player with
alternating updates). Memory holds three or four floats per
(infoset, action): regret sum, strategy sum, current strategy and pending
regret. Kuhn has 12 infosets with 2 actions each, so this is tiny. A
10,000-iteration run takes about half a second in pure Python.

---

## 5. Kuhn poker, solved

### 5.1 Rules

Three cards (J < Q < K). Each player antes 1 and gets one card. Player 0
acts first; there is one bet size of 1 and no raises. Encoding: `p` =
check/fold, `b` = bet/call.

| History | Meaning | Payoff to P0 |
|---|---|---|
| `pp` | check, check | ±1 at showdown |
| `bp` | P0 bets, P1 folds | +1 |
| `bb` | P0 bets, P1 calls | ±2 at showdown |
| `pbp` | check, P1 bets, P0 folds | −1 |
| `pbb` | check, P1 bets, P0 calls | ±2 at showdown |

Each player has 3 cards × 2 decision points = 6 infosets, 12 in total. The
tree is drawn in the docstring of `kuhn.py`.

### 5.2 The equilibrium family

For any $\alpha \in [0, 1/3]$:

| Infoset | Player 0 plays | | Infoset | Player 1 plays |
|---|---|---|---|---|
| J: | bet w.p. $\alpha$ (bluff) | | J:p | bet w.p. 1/3 (bluff) |
| Q: | check | | Q:p | check |
| K: | bet w.p. $3\alpha$ (otherwise slow-play) | | K:p | bet |
| J:pb | fold | | J:b | fold |
| Q:pb | call w.p. $\alpha + 1/3$ | | Q:b | call w.p. 1/3 |
| K:pb | call | | K:b | call |

Game value: $-1/18$ for player 0.

The cards play the classic poker roles:

* **King**: a value hand. It always calls. Player 0 sometimes *checks* it
  (slow-plays) to induce a bluff from player 1's Jack.
* **Queen**: a bluff-catcher. Betting it is pointless: worse hands fold and
  better hands call. It decides whether to call based on how often the
  opponent bluffs.
* **Jack**: never calls, because it can't beat anything. It is the natural
  bluff: if it checks it loses the showdown anyway, so betting is the only
  way to win.

### 5.3 Where the fractions come from: indifference again

**Player 1 bluffs the Jack 1/3 of the time after a check.** This makes
player 0's Queen indifferent between calling and folding. Player 0 holds Q
and has checked; player 1 holds J or K with equal prior probability. Player 1
bets K always and J with probability $q$, so given a bet,
$P(K) = \frac{1}{1+q}$ and $P(J) = \frac{q}{1+q}$. Folding loses the ante:
$-1$. Calling: $-2 \cdot P(K) + 2 \cdot P(J)$. Setting the two equal:

$$
\frac{-2 + 2q}{1+q} = -1 \;\Rightarrow\; q = \tfrac13 .
$$

**Player 1 calls with the Queen 1/3 of the time.** This makes player 0's
Jack indifferent between bluffing and checking. Checking J loses 1 (player 1
bets K, J folds; player 1 checks Q, J loses the showdown). Bluffing with
$c$ = player 1's Queen-calling frequency: against K, $-2$; against Q,
$c \cdot (-2) + (1 - c) \cdot (+1)$. Averaging over K and Q:
$\tfrac12(-2) + \tfrac12(1 - 3c) = -1 \Rightarrow c = 1/3$.

**Why $\alpha$ is free.** Player 1's Queen facing a bet sees K-bets and
J-bluffs in the ratio $3\alpha : \alpha$, so $P(K \mid \text{bet}) = 3/4$
whatever $\alpha$ is. Calling earns $\frac34(-2) + \frac14(2) = -1$, the same
as folding. What has to be right is the **ratio of value bets to bluffs**,
not the overall bluffing frequency. That is a real poker lesson. Similarly,
player 0's Queen-calling frequency $\alpha + 1/3$ is what keeps player 1's
Jack bluff indifferent given how many Kings player 0 checks.

### 5.4 What the solver shows

```
$ python -m cfr kuhn --variant cfr+ -n 2000
  quantity                         learned   theory              target
  P0 bets J (bluff) = alpha         0.2227   free in [0, 1/3]
  P0 bets K (value)                 0.6681   3*alpha             0.6682
  P0 calls with Q (bluff-catch)     0.5561   alpha + 1/3         0.5561
  P1 bets J after check (bluff)     0.3335   1/3                 0.3333
  P1 calls with Q (bluff-catch)     0.3336   1/3                 0.3333
  game value for P0                -0.0556   -1/18              -0.0556
```

CFR lands on *some* member of the family; here $\alpha \approx 0.22$.
Different variants and seeds settle on different $\alpha$. The average
strategy converges to the *set* of equilibria, not to a particular one. The
relations $3\alpha$ and $\alpha + 1/3$ hold within about $10^{-4}$, though.

**Breaking the equilibrium on purpose.** Save a strategy with `--save`, edit
the JSON, and run `python -m cfr eval`. Some results, each starting from the
$\alpha = 1/6$ equilibrium:

| Edit | Who gains vs. equilibrium | How much per hand |
|---|---|---|
| P1 never bluffs J (`J:p` bet → 0) | P0 | +1/9 ≈ 0.111 |
| P1 always calls with Q (`Q:b` call → 1) | P0 | +1/9 ≈ 0.111 |
| P0 always bets K (`K:` bet → 1) | P1 | +1/12 ≈ 0.083 |
| P0 never bluffs and never slow-plays, $\alpha = 0$ | nobody | 0 (still an equilibrium) |

Add `--show-br` to see *how* the best response exploits each leak. For
example, against a player 1 who never bluffs, player 0's best response folds
the Queen to every bet.

### 5.5 Convergence

`python -m cfr compare -n 100000`, exploitability in chips per hand:

| N | vanilla (simult.) | vanilla (altern.) | chance-sampling | CFR+ |
|---:|---:|---:|---:|---:|
| 10 | 9.6e-02 | 6.9e-02 | 2.7e-01 | 3.3e-02 |
| 100 | 2.6e-02 | 8.2e-03 | 1.0e-01 | 1.2e-03 |
| 1,000 | 7.3e-03 | 9.4e-04 | 1.8e-02 | 8.7e-05 |
| 10,000 | 2.3e-03 | 1.1e-04 | 6.3e-03 | 9.6e-06 |
| 100,000 | 6.8e-04 | 1.7e-05 | 1.9e-03 | 2.1e-06 |

Vanilla CFR with simultaneous updates follows the theoretical $1/\sqrt{T}$
rate: 10× the iterations gives about 3.2× less exploitability. Alternating
updates and CFR+ do much better in practice. Chance sampling is noisy per
iteration, but each iteration walks 1 of the 6 deals, so compare it against
vanilla at 6× the iteration count.

---

## 6. Variants

### 6.1 Simultaneous vs. alternating updates

The original paper updates both players in one walk. *Alternating* updates
do a walk for player 0, commit, then a walk for player 1 against player 0's
updated strategy. Each iteration costs twice as much, but in practice
convergence is faster even per unit of work (compare the first two columns
above at equal cost, e.g. alternating at $N$ vs. simultaneous at $2N$).
`--alternating`.

### 6.2 CFR+ (Tammelin, 2014)

Three changes to vanilla CFR:

1. **Regret matching+**: after each iteration, clip cumulative regret at zero,
   $R \leftarrow \max(R + r_t, 0)$. An action that was bad for a long time can
   come back as soon as it becomes good, instead of first working off a large
   negative balance. The clipping has to happen once per iteration, after
   all histories have been added (see `_commit`).
2. **Linear averaging**: iteration $t$'s strategy gets weight $t$ in the
   average, so later and better strategies count more (`_avg_weight`).
3. **Alternating updates**: always on.

The worst-case bound is unchanged, but in practice CFR+ is often orders of
magnitude faster. It was the algorithm used to essentially solve heads-up
limit hold'em (Bowling et al., 2015). `--variant cfr+`.

### 6.3 Monte Carlo CFR (Lanctot et al., 2009)

Instead of walking the whole tree, *sample* part of it and use
importance-weighted, unbiased estimates of the counterfactual values:

* **Chance sampling** (implemented here): sample one deal per iteration and
  walk all player actions below it. The chance probability $p$ and the
  sampling probability $q$ cancel, so the code simply does not multiply
  `chance_reach` at the sampled node. `--variant chance-sampling`.
* **External sampling**: also sample the *opponent's* actions (and chance),
  but walk all of the updating player's actions. This is the workhorse for
  large games; Pluribus's blueprint used a variant of it.
* **Outcome sampling**: sample a single path through the whole tree. It is
  the cheapest per iteration, has the highest variance, and works online.

### 6.4 Further variants

* **Linear CFR / Discounted CFR (DCFR)** (Brown and Sandholm, 2019): discount
  early iterations' regrets and averages by $t^\alpha$, $t^\beta$, $t^\gamma$
  schedules. DCFR with $(\alpha, \beta, \gamma) = (1.5, 0, 2)$ is a strong
  default.
* **Predictive / optimistic CFR (PCFR+)**: use the last instantaneous regret
  as a prediction of the next. Even faster on many games.
* **Deep CFR** (Brown et al., 2019): replace the regret and strategy tables
  with neural networks trained on sampled regrets, so similar infosets share
  information without hand-made abstraction.

Exercise: implement DCFR in `_commit` and `_avg_weight`. It takes about five
lines.

---

## 7. From toys to real poker solvers

| Game | Infosets (approx.) |
|---|---|
| Kuhn poker | 12 |
| Leduc hold'em | ~10³ |
| Heads-up limit hold'em | ~3 × 10¹⁴ |
| Heads-up no-limit hold'em | ~10¹⁶⁰ decision points |

The CFR loop in `solver.py` is the same one used at the top of this table.
What changes is how the game is represented and how much of it is visited:

1. **Abstraction.** *Card abstraction* groups strategically similar hands
   into buckets, e.g. by equity distribution, and merges suit-isomorphic
   hands. *Action abstraction* allows only a few bet sizes. CFR solves the
   abstract game; at play time, opponents' off-tree bets are mapped
   ("translated") onto the nearest abstract actions. In this repo's terms, an
   abstraction is a coarser `infoset_key` plus fewer `legal_actions`.

2. **Vectorized, public-tree CFR ("ranges").** Instead of one tree per deal,
   walk the tree of *public* states (the betting sequence and board cards) and
   carry, for each private hand, a vector of reach probabilities. Player
   $-i$'s reach vector is player $i$'s view of the opponent's **range**, and
   the returned counterfactual values form a vector over $i$'s hands.
   Terminal showdown evaluation then becomes a fast vector operation.
   Commercial post-flop solvers work this way: you give them a board, a bet
   tree and both players' starting ranges, and they run a CFR-family
   algorithm on that subgame. The best-response code in `solver.best_response`
   does the same Bayesian range weighting in scalar form.

3. **Sampling.** MCCFR (external sampling in particular) makes iterations
   cheap enough for huge trees.

4. **Search and subgame solving.** Rather than solving the whole game in
   advance at full resolution, compute a coarse *blueprint*, then solve the
   current subgame more finely during play. Safe re-solving techniques keep
   the refined strategy from becoming more exploitable than the blueprint.
   Examples:
   * Libratus (Brown and Sandholm, 2017) beat top professionals at heads-up
     no-limit using a blueprint plus nested subgame solving.
   * DeepStack (Moravčík et al., 2017) re-solves at every decision with
     depth-limited CFR, using neural networks to estimate counterfactual
     values beyond the depth limit.
   * Pluribus (Brown and Sandholm, 2019) applied MCCFR blueprints and
     depth-limited search to six-player no-limit hold'em.

5. **Evaluation.** Exact exploitability needs a full best-response walk,
   which is trivial here but enormous for no-limit. Researchers use
   approximations such as *local best response* (LBR).

6. **More than two players.** The guarantees in sections 2.3 and 4.2 are for
   two-player zero-sum games. With three or more players, CFR still
   minimizes each player's regret, but the average need not be a Nash
   equilibrium, and an equilibrium no longer guarantees a non-negative
   result. Pluribus works well empirically without that guarantee.

---

## 8. Code map

| Concept | Where |
|---|---|
| Regret matching | `regret_matching.regret_matching` |
| Normal-form self-play / exploiting a fixed bot | `rps.self_play`, `rps.train_vs_fixed` |
| Extensive-form game interface | `game.Game` |
| Information set definition | `KuhnPoker.infoset_key`, `RPSGame.infoset_key` |
| Per-infoset tables | `solver.InfoSetNode` |
| Reach probabilities $\pi_i$, $\pi_c$ | `reach`, `chance_reach` in `CFRSolver._traverse` |
| Counterfactual regret update | `_traverse`, "Counterfactual reach" block |
| Reach-weighted average strategy | `_traverse`, `strategy_sum` update |
| Freezing $\sigma^t$, committing regrets, RM+ | `CFRSolver._commit` |
| Chance sampling (MCCFR) | `_traverse`, chance-node branch |
| CFR+ linear averaging | `CFRSolver.iterate` (`_avg_weight`) |
| Best response with Bayesian beliefs | `solver.best_response` |
| Exploitability / NashConv | `solver.exploitability`, `solver.nash_conv` |
| Closed-form Kuhn equilibrium | `kuhn.nash_policy` |

---

## 9. Exercises

1. In `rps.self_play`, return the *current* strategy instead of the average
   and watch exploitability fail to converge.
2. In `_traverse`, accumulate `strategy_sum` without the `own_reach` factor.
   Does Kuhn still converge? How close does exploitability get to 0? (Kuhn is
   forgiving here. Explain why from the structure of player 0's tree.)
3. Move regret matching into the middle of the walk: update `regret_sum`
   directly instead of `pending_regret`, and recompute `node.strategy`
   immediately. Compare convergence with `python -m cfr compare`.
4. Implement **external sampling MCCFR** as a fourth variant. Hint: at the
   opponent's nodes, sample one action from $\sigma^t$; at the updating
   player's nodes, walk all actions; at chance nodes, sample.
5. Implement **DCFR** (section 6.4).
6. Add **Leduc hold'em** as a new `Game`: a 6-card deck (two suits of J, Q,
   K), two betting rounds, a public card and raises. The solver should run
   unchanged; only `game.py`'s interface has to be implemented.
7. Add a third player to Kuhn poker (4-card deck). Run CFR and check whether
   the result is an equilibrium, by computing each player's best-response
   gain.

---

## 10. References

* H. W. Kuhn. *A simplified two-person poker.* Contributions to the Theory of
  Games, 1950.
* S. Hart and A. Mas-Colell. *A simple adaptive procedure leading to
  correlated equilibrium.* Econometrica, 2000. (Regret matching.)
* M. Zinkevich, M. Johanson, M. Bowling and C. Piccione. *Regret minimization
  in games with incomplete information.* NeurIPS 2007. (CFR.)
* M. Lanctot, K. Waugh, M. Zinkevich and M. Bowling. *Monte Carlo sampling
  for regret minimization in extensive games.* NeurIPS 2009. (MCCFR.)
* T. Neller and M. Lanctot. *An introduction to counterfactual regret
  minimization.* EAAI Model AI Assignments, 2013. (The classic tutorial,
  covering RPS and Kuhn as here. Note section 4.5, item 1.)
* O. Tammelin. *Solving large imperfect information games using CFR+.* 2014.
* M. Bowling, N. Burch, M. Johanson and O. Tammelin. *Heads-up limit hold'em
  poker is solved.* Science, 2015.
* M. Moravčík et al. *DeepStack: Expert-level artificial intelligence in
  heads-up no-limit poker.* Science, 2017.
* N. Brown and T. Sandholm. *Superhuman AI for heads-up no-limit poker:
  Libratus beats top professionals.* Science, 2018.
* N. Brown and T. Sandholm. *Solving imperfect-information games via
  discounted regret minimization.* AAAI 2019. (Linear CFR / DCFR.)
* N. Brown, A. Lerer, S. Gross and T. Sandholm. *Deep counterfactual regret
  minimization.* ICML 2019.
* N. Brown and T. Sandholm. *Superhuman AI for multiplayer poker.* Science,
  2019. (Pluribus.)
* D. Koller, N. Megiddo and B. von Stengel. *Fast algorithms for finding
  randomized strategies in game trees.* STOC 1994. (Sequence form.)
