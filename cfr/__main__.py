"""
Command-line front end.  Run ``python -m cfr --help``.

Subcommands
-----------
rps      regret matching on Rock-Paper-Scissors (self-play or vs a fixed bot)
kuhn     solve Kuhn poker with CFR / chance-sampled CFR / CFR+
compare  race the CFR variants on Kuhn poker and tabulate exploitability
eval     measure exploitability of a Kuhn strategy saved as JSON
play     play Kuhn poker against a solved strategy
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from typing import Optional

from . import kuhn as kuhn_mod
from . import rps as rps_mod
from .kuhn import KuhnPoker
from .solver import CFRSolver, Policy, best_response, expected_values, exploitability

# ---------------------------------------------------------------------------
# Rock-Paper-Scissors
# ---------------------------------------------------------------------------


def parse_triple(text: str) -> list[float]:
    values = [float(x) for x in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated numbers")
    return values


def parse_matrix(text: str) -> list[list[float]]:
    rows = [parse_triple(row) for row in text.split(";")]
    if len(rows) != 3:
        raise argparse.ArgumentTypeError("expected three ';'-separated rows")
    return rows


def cmd_rps(args: argparse.Namespace) -> None:
    if args.payoffs:
        matrix, label = args.payoffs, "custom"
    else:
        matrix = rps_mod.BIASED_PAYOFFS if args.matrix == "biased" else rps_mod.STANDARD_PAYOFFS
        label = args.matrix
    print(f"Payoff matrix ({label}), rows = P0 action, cols = P1 action:")
    print("            " + "".join(f"{a:>10}" for a in rps_mod.ACTIONS))
    for name, row in zip(rps_mod.ACTIONS, matrix):
        print(f"  {name:>9} " + "".join(f"{v:>10g}" for v in row))
    print()

    log_every = args.log_every or max(1, args.iterations // 10)

    # Options left unset on the command line are None so that main() can tell
    # which flags were actually passed; fill in the real defaults here.
    mode = args.mode or "expected"
    init_regret = 1.0 if args.init_regret is None else args.init_regret
    variant = args.variant or "vanilla"

    if args.extensive:
        # Same game through the generic extensive-form CFR solver.
        game = rps_mod.RPSGame(matrix)
        solver = CFRSolver(game, variant=variant, alternating=args.alternating, seed=args.seed)
        print(f"Generic CFR solver, variant={variant}, alternating={solver.alternating}")
        if label == "standard":
            print("(Starting from uniform = the equilibrium, so expect no movement at all.)")
        def report(s: CFRSolver) -> None:
            print(f"{s.iteration:>9}  expl={exploitability(game, s.average_policy()):9.6f}")
        solver.train(args.iterations, report, log_every)
        print_policy(game, solver.average_policy(), ["P0", "P1"], "Average strategy")
        return

    if args.opponent:
        opp = rps_mod.normalize(args.opponent)
        print(f"Learning against a FIXED opponent playing {rps_mod._fmt(opp)}")
        print("The average strategy should converge to a best response.\n")
        learner = rps_mod.train_vs_fixed(opp, matrix, args.iterations, log_every)
        values = rps_mod.action_values(matrix, 0, opp)
        print("\nValue of each pure action vs this opponent: "
              + ", ".join(f"{a} {v:+.3f}" for a, v in zip(rps_mod.ACTIONS, values)))
        print("Final average strategy: "
              + ", ".join(f"{a} {p:.4f}" for a, p in zip(rps_mod.ACTIONS, learner.average_strategy())))
        return

    print(f"Self-play regret matching, mode={mode}, {args.iterations} iterations")
    print("Watch the CURRENT strategy wander while the AVERAGE settles down.\n")
    p0, p1, _ = rps_mod.self_play(
        matrix, args.iterations, mode, args.seed, init_regret, log_every
    )
    avg0, avg1 = p0.average_strategy(), p1.average_strategy()
    print()
    print("Final average strategies:")
    print("  P0: " + ", ".join(f"{a} {p:.4f}" for a, p in zip(rps_mod.ACTIONS, avg0)))
    print("  P1: " + ", ".join(f"{a} {p:.4f}" for a, p in zip(rps_mod.ACTIONS, avg1)))
    if label in rps_mod.KNOWN_NASH:
        nash = rps_mod.KNOWN_NASH[label]
        print("  Nash equilibrium: " + ", ".join(f"{a} {p:.4f}" for a, p in zip(rps_mod.ACTIONS, nash)))
    print(f"  Exploitability of the average profile: {rps_mod.exploitability(matrix, avg0, avg1):.6f}")


# ---------------------------------------------------------------------------
# Kuhn poker
# ---------------------------------------------------------------------------


def print_policy(game, policy: Policy, keys, title: str) -> None:
    print(f"\n{title}:")
    print(f"  {'infoset':<8} {'situation':<38} action probabilities")
    for key in keys:
        if key not in policy:
            continue
        dist = policy[key]
        actions = "   ".join(f"{game.action_name(key, a):>5} {p:.3f}" for a, p in dist.items())
        print(f"  {key:<8} {game.describe_infoset(key):<38} {actions}")


def print_kuhn_analysis(policy: Policy) -> None:
    """Compare a learned strategy with the closed-form equilibrium family."""
    def p(key: str) -> float:  # probability of the aggressive action 'b'
        return policy.get(key, {}).get(kuhn_mod.BET, float("nan"))

    alpha = p("J:")
    game = KuhnPoker()
    value = expected_values(game, policy)[0]
    rows = [
        ("P0 bets J (bluff) = alpha", alpha, "free in [0, 1/3]", None),
        ("P0 bets Q", p("Q:"), "0", 0.0),
        ("P0 bets K (value) ", p("K:"), "3*alpha", 3 * alpha),
        ("P0 calls with J", p("J:pb"), "0", 0.0),
        ("P0 calls with Q (bluff-catch)", p("Q:pb"), "alpha + 1/3", alpha + 1 / 3),
        ("P0 calls with K", p("K:pb"), "1", 1.0),
        ("P1 bets J after check (bluff)", p("J:p"), "1/3", 1 / 3),
        ("P1 bets Q after check", p("Q:p"), "0", 0.0),
        ("P1 bets K after check", p("K:p"), "1", 1.0),
        ("P1 calls with J", p("J:b"), "0", 0.0),
        ("P1 calls with Q (bluff-catch)", p("Q:b"), "1/3", 1 / 3),
        ("P1 calls with K", p("K:b"), "1", 1.0),
    ]
    print("\nComparison with the closed-form equilibrium family:")
    print(f"  {'quantity':<31} {'learned':>8}   {'theory':<17} {'target':>8}")
    for name, learned, formula, target in rows:
        tgt = "" if target is None else f"{target:8.4f}"
        print(f"  {name:<31} {learned:8.4f}   {formula:<17} {tgt}")
    print(f"  {'game value for P0':<31} {value:8.4f}   {'-1/18':<17} {kuhn_mod.GAME_VALUE:8.4f}")


def cmd_kuhn(args: argparse.Namespace) -> None:
    game = KuhnPoker()
    solver = CFRSolver(game, variant=args.variant, alternating=args.alternating, seed=args.seed)
    log_every = args.log_every or max(1, args.iterations // 10)
    print(f"Kuhn poker: variant={args.variant}, alternating={solver.alternating}, "
          f"iterations={args.iterations}\n")
    print(f"{'iteration':>9}  {'exploitability':>14}  {'value(P0)':>10}  {'seconds':>8}")

    csv_rows = []
    start = time.perf_counter()

    def report(s: CFRSolver) -> None:
        policy = s.average_policy()
        values = expected_values(game, policy)
        expl = exploitability(game, policy, values)  # reuse values: one fewer tree walk
        value = values[0]
        elapsed = time.perf_counter() - start
        csv_rows.append((s.iteration, expl, value, elapsed))
        print(f"{s.iteration:>9}  {expl:>14.8f}  {value:>10.6f}  {elapsed:>8.2f}")

    solver.train(args.iterations, report, log_every)

    policy = solver.average_policy()
    order = kuhn_mod.infoset_order()
    print_policy(game, policy, order, "Average strategy (the approximate equilibrium)")
    if args.show_current:
        print_policy(game, solver.current_policy(), order, "Current strategy sigma_T (NOT the answer)")
    if args.show_regrets:
        print("\nCumulative regrets:")
        for key in order:
            node = solver.nodes.get(key)
            if node:
                parts = "   ".join(f"{game.action_name(key, a):>5} {r:+10.3f}"
                                   for a, r in zip(node.actions, node.regret_sum))
                print(f"  {key:<8} {parts}")
    if args.show_br:
        for player in (0, 1):
            val, br = best_response(game, policy, player)
            keys = [k for k in order if k in br]
            print_policy(game, br, keys, f"Best response for P{player} against it (value {val:+.6f})")
    print_kuhn_analysis(policy)

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["iteration", "exploitability", "value_p0", "seconds"])
            writer.writerows(csv_rows)
        print(f"\nWrote convergence log to {args.csv}")
    if args.save:
        save_policy(args.save, policy, {
            "variant": args.variant,
            "alternating": solver.alternating,
            "iterations": solver.iteration,
            "exploitability": exploitability(game, policy),
        })
        print(f"Saved strategy to {args.save}")


def save_policy(path: str, policy: Policy, meta: dict) -> None:
    with open(path, "w") as fh:
        json.dump({"meta": meta, "policy": policy}, fh, indent=2)


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def load_policy(path: str) -> Policy:
    """Load a Kuhn strategy from JSON and check that it is a valid strategy.

    Hand-edited files are easy to get subtly wrong -- e.g. setting "b" to 0
    but forgetting to set "p" to 1. Evaluating such a file as-is would
    silently compute values for something that is not a probability
    distribution. So: unknown actions and negative probabilities are errors,
    and distributions that don't sum to 1 are renormalized with a warning.
    """
    with open(path) as fh:
        data = json.load(fh)
    raw = data.get("policy", data)
    legal = (kuhn_mod.PASS, kuhn_mod.BET)
    known = kuhn_mod.infoset_order()

    def fail(message: str) -> None:
        sys.exit(f"error: {path}: {message}")

    policy: Policy = {}
    for key, dist in raw.items():
        if key not in known:
            warn(f"unknown infoset {key!r} ignored (keys look like 'Q:pb')")
            continue
        if not isinstance(dist, dict):
            fail(f"infoset {key!r}: expected an object like {{\"p\": 0.7, \"b\": 0.3}}")
        extra = sorted(set(dist) - set(legal))
        if extra:
            fail(f"infoset {key!r}: unknown action(s) {extra}; actions are 'p' and 'b'")
        probs = [dist.get(a, 0.0) for a in legal]
        if any(not isinstance(p, (int, float)) or p < 0 for p in probs):
            fail(f"infoset {key!r}: probabilities must be non-negative numbers")
        total = sum(probs)
        if total <= 0:
            fail(f"infoset {key!r}: probabilities sum to 0")
        if abs(total - 1.0) > 1e-6:
            warn(f"infoset {key!r}: probabilities sum to {total:g}, renormalizing")
        policy[key] = {a: p / total for a, p in zip(legal, probs)}

    missing = [k for k in known if k not in policy]
    if missing:
        warn(f"infosets missing from {path}, treated as uniform: {', '.join(missing)}")
    return policy


def cmd_compare(args: argparse.Namespace) -> None:
    """Race the variants and print exploitability at log-spaced checkpoints."""
    game = KuhnPoker()
    checkpoints = []
    c = 10
    while c < args.iterations:
        checkpoints += [c, 3 * c] if 3 * c < args.iterations else [c]
        c *= 10
    checkpoints.append(args.iterations)

    configs = [
        ("vanilla (simult.)", "vanilla", False),
        ("vanilla (altern.)", "vanilla", True),
        ("chance-sampling", "chance-sampling", False),
        ("cfr+", "cfr+", True),
    ]
    results: dict[str, list[float]] = {}
    for label, variant, alternating in configs:
        solver = CFRSolver(game, variant=variant, alternating=alternating, seed=args.seed)
        row = []
        start = time.perf_counter()
        for cp in checkpoints:
            while solver.iteration < cp:
                solver.iterate()
            row.append(exploitability(game, solver.average_policy()))
        results[label] = row
        print(f"  ran {label:<18} in {time.perf_counter() - start:6.2f}s", file=sys.stderr)

    print("\nExploitability of the average strategy (chips/hand) after N iterations:\n")
    print(f"{'N':>9}  " + "  ".join(f"{label:>18}" for label, *_ in configs))
    for i, cp in enumerate(checkpoints):
        print(f"{cp:>9}  " + "  ".join(f"{results[label][i]:>18.2e}" for label, *_ in configs))
    print("\nNote: a chance-sampling iteration walks 1 deal instead of 6, so per unit of")
    print("compute it is ~6x further along than its row suggests.")


def cmd_eval(args: argparse.Namespace) -> None:
    game = KuhnPoker()
    if args.alpha is not None:
        policy = kuhn_mod.nash_policy(args.alpha)
        print(f"Closed-form equilibrium with alpha = {args.alpha}")
    else:
        policy = load_policy(args.file)
        print(f"Strategy loaded from {args.file}")
    order = kuhn_mod.infoset_order()
    print_policy(game, policy, order, "Strategy")
    values = expected_values(game, policy)
    print(f"\nValue for P0 when both seats play this strategy: {values[0]:+.6f}  (equilibrium: -1/18 = {kuhn_mod.GAME_VALUE:+.6f})")
    gains = []
    for player in (0, 1):
        val, br = best_response(game, policy, player)
        # Gain over the EQUILIBRIUM value v (not over this profile's own
        # self-play value). In a zero-sum game the v's cancel when the two
        # seats are added, so the average of these gains is exactly the
        # exploitability (THEORY.md section 1.2).
        eq_value = kuhn_mod.GAME_VALUE if player == 0 else -kuhn_mod.GAME_VALUE
        gains.append(val - eq_value)
        print(f"Best response for P{player}: wins {val:+.6f}/hand "
              f"(gain over equilibrium value: {gains[-1]:+.6f})")
        if args.show_br:
            print_policy(game, br, [k for k in order if k in br], f"Best response for P{player}")
    print(f"Exploitability (average of the two gains): {sum(gains) / 2:.8f} chips/hand")


def cmd_play(args: argparse.Namespace) -> None:
    game = KuhnPoker()
    if args.load:
        policy = load_policy(args.load)
        print(f"Bot strategy loaded from {args.load}.")
    else:
        print(f"Training the bot: {args.variant}, {args.iterations} iterations...", end=" ", flush=True)
        solver = CFRSolver(game, variant=args.variant, seed=args.seed)
        solver.train(args.iterations)
        policy = solver.average_policy()
        print(f"done (exploitability {exploitability(game, policy):.5f}).")
    rng = random.Random(args.seed)
    print("Each hand: ante 1, one card each from J/Q/K, single 1-chip bet.")
    print("Seats alternate every hand (going first is worth -1/18 per hand).")
    print("Keys: [c]heck/[b]et, or [f]old/[c]all when facing a bet; [q]uit.\n")

    total, hands = 0.0, 0
    human = 0 if args.seat is None else args.seat
    while True:
        deal = rng.choice([o for o, _ in game.chance_outcomes(game.initial_state())])
        state = game.next_state(game.initial_state(), deal)
        print(f"--- Hand {hands + 1}: you are P{human} ({'first' if human == 0 else 'second'} to act), "
              f"you hold the {'JQK'[deal[human]]} ---")
        while not game.is_terminal(state):
            player = game.current_player(state)
            key = game.infoset_key(state)
            facing = key.endswith("b")
            if player == human:
                prompt = "[f]old or [c]all? " if facing else "[c]heck or [b]et? "
                while True:
                    try:
                        choice = input(prompt).strip().lower()[:1]
                    except EOFError:
                        choice = "q"
                    if choice == "q":
                        print(f"\nYou played {hands} hands, net {total:+g} chips "
                              f"({total / max(hands, 1):+.3f}/hand).")
                        return
                    mapping = {"f": "p", "c": "b"} if facing else {"c": "p", "b": "b"}
                    if choice in mapping:
                        action = mapping[choice]
                        break
                print(f"  You {game.action_name(key, action)}.")
            else:
                probs = [policy.get(key, {}).get(a, 0.5) for a in game.legal_actions(state)]
                action = rng.choices(game.legal_actions(state), probs)[0]
                print(f"  Bot {game.action_name(key, action)}s.")
            state = game.next_state(state, action)
        result = game.returns(state)[human]
        folded = state[1] in ("bp", "pbp")
        bot_card = "JQK"[deal[1 - human]]
        reveal = "" if folded else f" Bot shows the {bot_card}."
        total += result
        hands += 1
        print(f"  {'You win' if result > 0 else 'You lose'} {abs(result):g}.{reveal} "
              f"Running total: {total:+g} over {hands} hands.\n")
        if args.seat is None:
            human = 1 - human


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cfr", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    variants = ("vanilla", "chance-sampling", "cfr+")

    p = sub.add_parser("rps", help="regret matching on Rock-Paper-Scissors")
    p.add_argument("-n", "--iterations", type=int, default=10_000)
    p.add_argument("--matrix", choices=("standard", "biased"), default="standard",
                   help="built-in payoff matrix (biased: Rock beats Scissors for 2)")
    p.add_argument("--payoffs", type=parse_matrix, metavar="'a,b,c;d,e,f;g,h,i'",
                   help="custom 3x3 payoff matrix for P0 (rows R,P,S)")
    # Several defaults below are None so main() can detect flags that would be
    # silently ignored in the chosen mode; cmd_rps fills in the real defaults.
    p.add_argument("--mode", choices=("expected", "sampled"), default=None,
                   help="self-play only: exact expected-value updates (default), "
                        "or learn from sampled play")
    p.add_argument("--opponent", type=parse_triple, metavar="R,P,S",
                   help="learn against a fixed opponent mix instead of self-play")
    p.add_argument("--init-regret", type=float, default=None,
                   help="self-play, expected mode only: scale of random initial regrets "
                        "(default 1.0; 0 = start at uniform)")
    p.add_argument("--extensive", action="store_true",
                   help="solve with the generic extensive-form CFR solver instead")
    p.add_argument("--variant", choices=variants, default=None,
                   help="with --extensive (default vanilla)")
    p.add_argument("--alternating", action="store_true", default=None,
                   help="with --extensive (always on for cfr+)")
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_rps)

    p = sub.add_parser("kuhn", help="solve Kuhn poker")
    p.add_argument("-n", "--iterations", type=int, default=10_000)
    p.add_argument("--variant", choices=variants, default="vanilla")
    p.add_argument("--alternating", action="store_true", default=None,
                   help="alternating updates (default off; always on for cfr+)")
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show-current", action="store_true", help="also print the last-iterate strategy")
    p.add_argument("--show-regrets", action="store_true", help="also print cumulative regrets")
    p.add_argument("--show-br", action="store_true", help="also print best responses to the result")
    p.add_argument("--csv", metavar="FILE", help="write the convergence log as CSV")
    p.add_argument("--save", metavar="FILE", help="save the average strategy as JSON")
    p.set_defaults(func=cmd_kuhn)

    p = sub.add_parser("compare", help="race the CFR variants on Kuhn poker")
    p.add_argument("-n", "--iterations", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("eval", help="exploitability of a saved Kuhn strategy")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("file", nargs="?", help="JSON written by 'kuhn --save' (may be hand-edited)")
    group.add_argument("--alpha", type=float, help="evaluate the closed-form equilibrium instead")
    p.add_argument("--show-br", action="store_true", help="print the best responses")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("play", help="play Kuhn poker against the solver")
    p.add_argument("--load", metavar="FILE", help="use a saved strategy instead of training")
    p.add_argument("--variant", choices=variants, default="cfr+")
    p.add_argument("-n", "--iterations", type=int, default=2_000)
    p.add_argument("--seat", type=int, choices=(0, 1), help="always sit in this seat")
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_play)
    return parser


def check_rps_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """RPS has three modes (self-play, vs fixed opponent, extensive-form CFR),
    each using a different subset of flags. Refuse combinations that would
    otherwise be silently ignored."""
    if args.extensive:
        mode_name, unused = "--extensive", [
            ("--opponent", args.opponent is not None),
            ("--mode", args.mode is not None),
            ("--init-regret", args.init_regret is not None),
        ]
    elif args.opponent is not None:
        mode_name, unused = "--opponent", [
            ("--mode", args.mode is not None),
            ("--init-regret", args.init_regret is not None),
            ("--variant", args.variant is not None),
            ("--alternating", args.alternating is not None),
        ]
    else:
        mode_name, unused = "self-play", [
            ("--variant", args.variant is not None),
            ("--alternating", args.alternating is not None),
        ]
        if args.mode == "sampled" and args.init_regret is not None:
            unused.append(("--init-regret", True))
    ignored = [flag for flag, used in unused if used]
    if ignored:
        parser.error(f"{', '.join(ignored)} cannot be used in {mode_name} mode "
                     "(see 'python -m cfr rps -h')")


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "rps":
        check_rps_flags(parser, args)
    args.func(args)


if __name__ == "__main__":
    main()
