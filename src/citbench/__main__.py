"""Command-line entry point for single-law evaluations or a full comparison."""

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np

from . import compare, power, type1, CandidateBank, continuous
from .examples import dummy, ridge_gcm


def _methods(specs):
    """Load explicit module:function adapters from the active Python environment."""
    result = {}
    for spec in specs:
        if spec in result:
            raise ValueError(f"Duplicate method: {spec}")
        if spec == "dummy":
            result[spec] = dummy
            continue
        module, sep, name = spec.partition(":")
        if not module or not sep or not name:
            raise ValueError("Supply dummy or module:function")
        result[spec] = getattr(import_module(module), name)
        if not callable(result[spec]):
            raise ValueError(f"{spec} is not callable")
    return result or {"ridge_gcm": ridge_gcm}


def main():
    """Run a benchmark with separate output files for each hypothesis."""
    parser = argparse.ArgumentParser(
        prog="citbench", description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default="both",
        choices=["both", "type1", "power", "reproduce", "plot", "list"],
    )
    parser.add_argument("--method", action="append", help="repeatable dummy or module:function")
    parser.add_argument("--panel")
    parser.add_argument("--mechanism", choices=continuous.MECH)
    parser.add_argument("--eta", type=float)
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        help="show or hide trial progress on stderr",
    )
    parser.add_argument("--trials", type=int)
    parser.add_argument("--seed", type=int, help="custom test RNG seed")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="pinned real-panel input")
    group.add_argument("--bank", type=Path, help="new same-source candidate bank")
    parser.add_argument("--out", type=Path, help="fresh output directory")
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name("inputs.json").read_text())
    supplied = set(vars(args)) - {"mode"}
    allowed = {
        "list": set(),
        "plot": {"out", "panel", "mechanism"},
        "reproduce": {"out", "panel", "input", "workers", "progress"},
    }.get(
        args.mode,
        {
            "method",
            "panel",
            "mechanism",
            "eta",
            "workers",
            "progress",
            "trials",
            "seed",
            "input",
            "bank",
            "out",
        },
    )
    if args.mode == "type1":
        allowed.discard("eta")
    if "bank" in supplied:
        allowed -= {"panel", "mechanism"}
    if supplied - allowed:
        parser.error(
            "Unsupported options for this design: "
            + ", ".join("--" + k for k in sorted(supplied - allowed))
        )
    if args.mode == "list":
        for panel in [*continuous.PANELS, *pins]:
            print(panel, len(compare(panel=panel, trials=1).rows), "baselines")
        return
    defaults = dict(
        method=[],
        panel="sim384",
        mechanism="direction",
        eta=0.5,
        workers=1,
        progress=None,
        trials=1000,
        seed=0,
        input=None,
        bank=None,
        out=None,
    )
    args = argparse.Namespace(**(defaults | vars(args)))
    binary = args.panel in pins
    if args.panel not in continuous.PANELS and (not binary or args.mode in ("plot", "reproduce")):
        parser.error(f"Unsupported panel for {args.mode}: {args.panel}")
    if binary and "mechanism" in supplied:
        parser.error("The binary panel determines its mechanism")
    if args.mode == "plot":
        from .plots import plot, reference

        print(
            plot(
                reference(args.panel, args.mechanism),
                args.out or "figures",
                design=f"{args.panel} / {args.mechanism}",
            )
        )
        return
    if args.workers < 1 or args.trials < 1 or args.seed < 0:
        parser.error("Supply positive workers and trials and a nonnegative seed")
    if not args.bank and args.trials > 1000:
        parser.error("Reference panels support at most 1000 trials")
    expected = pins.get(args.panel) or continuous.PINS.get(args.panel, (None, None))[1]
    if bool(expected) != bool(args.input):
        parser.error("Supply --input exactly for frozen real panels")
    source = args.bank or args.input
    if source:
        try:
            digest = continuous.sha(source)
        except OSError as exc:
            parser.error(str(exc))
        if expected and digest != expected:
            parser.error(f"Incorrect input for {args.panel}, expected SHA-256 {expected}")
    if args.mode == "reproduce":
        if args.out is None:
            parser.error("Use reproduce --out DIR [--panel PANEL] [--input FILE]")
        continuous.run(
            args.panel,
            args.out,
            workers=args.workers,
            input_path=args.input,
            progress=args.progress,
        )
        print(args.out / "results/main" / args.panel)
        return
    if args.mode == "type1":
        args.eta = 0.0
    elif not 0 < args.eta <= 1:
        parser.error("Power requires 0 < eta <= 1")
    elif not args.bank and args.eta not in continuous.LEVELS:
        parser.error("Reference power requires eta in (.25, .5, 1)")
    try:
        methods = _methods(args.method)
        bank = CandidateBank.load(args.bank) if args.bank else None
    except (ImportError, AttributeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    if bank is not None and not args.method and bank.n < 6:
        parser.error("The default ridge_gcm requires at least six sources")
    levels = {"type1": 0.0, "power": args.eta}
    if args.mode != "both":
        levels = {args.mode: args.eta}
    if args.out:
        from .repro import _environment

        config = dict(
            vars(args),
            schema_version=1,
            environment=_environment(),
            alpha=0.05,
            methods=list(methods),
            levels=levels,
            n=bank.n if bank else continuous.N,
        )
        if bank is not None:
            config.update(panel=None, mechanism="candidate_bank", data_seed=0)
        elif binary:
            config.update(mechanism=args.panel)
        if source:
            config["input_sha256"] = digest
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    for metric, eta in levels.items():
        opts = dict(
            trials=args.trials, workers=args.workers, seed=args.seed, progress=args.progress
        )
        if bank is None:
            result = compare(
                methods,
                panel=args.panel,
                mechanism=args.mechanism,
                input_path=args.input,
                eta=eta,
                **opts,
            )
            rows, ev, decisions = result.rows, result.evaluation, result.decisions
        else:
            ev = (
                power(methods, draw=bank.draw, eta=eta, **opts)
                if eta
                else type1(methods, draw=bank.draw, **opts)
            )
            rows, decisions = ev.summary(), ev.pvalues <= ev.alpha
        stream = (args.out / f"{metric}.csv").open("x", newline="") if args.out else sys.stdout
        try:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        finally:
            if args.out:
                stream.close()
        if args.out:
            np.savez_compressed(
                args.out / f"{metric}.npz",
                decisions=decisions,
                names=[r["method"] for r in rows],
                methods=ev.methods,
                pvalues=ev.pvalues,
                trial=np.arange(args.trials),
            )
            print(args.out / f"{metric}.csv")


if __name__ == "__main__":
    main()
