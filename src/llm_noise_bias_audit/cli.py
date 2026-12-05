"""Command ``llm-noise-bias-audit``: run audits from the terminal, without writing Python.

Examples::

    llm-noise-bias-audit "Is this email spam? 'You won a prize!'"
    llm-noise-bias-audit "How likely is rain tomorrow? Answer in %." --save report.html
    llm-noise-bias-audit estimate "Is this spam?" --models cloud --repetitions 20
    llm-noise-bias-audit compare "How likely is a recession in 2027? Answer in %."
    llm-noise-bias-audit anchoring "Price of a used 2018 VW Golf in euros?" --anchor 50000
    llm-noise-bias-audit check openai/gpt-4o-mini --ask-key openai
    llm-noise-bias-audit open report.xlsx --analysis noise
    llm-noise-bias-audit app

Without a command word, the text is audited (the first example). Practice models are
used unless you name others with ``--models``; they are free and need no API key.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any

from llm_noise_bias_audit import __version__

COMMANDS = ("audit", "estimate", "compare", "anchoring", "framing", "order", "check",
            "open", "app")


def _settings_parser() -> argparse.ArgumentParser:
    """Options shared by every command that asks models a question."""
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("what to ask and how often")
    g.add_argument("--models", nargs="+", default=["practice"], metavar="MODEL",
                   help="'practice' (default, free), 'cloud', 'ollama' or ids such as "
                        "openai/gpt-4o-mini ollama/gemma3:1b custom/my-server")
    g.add_argument("--repetitions", "-n", type=int, default=None,
                   help="fresh conversations per model (default 10; 20 for anchoring/framing)")
    g.add_argument("--answer", metavar="FORMAT",
                   help="yes/no, percentage, number, scale, choice, ranking or confidence "
                        "(default: guessed from the question)")
    g.add_argument("--options", metavar="A,B,C",
                   help="categories for 'choice' or items for 'ranking', comma-separated")
    g.add_argument("--scale", nargs=2, type=int, metavar=("LOW", "HIGH"),
                   help="range for 'scale', e.g. --scale 1 5")
    g.add_argument("--truth", metavar="NUMBER", help="the correct answer, if known")
    g.add_argument("--analysis", help="noise (spread of the answers), audit (noise audit: "
                                      "level, pattern and occasion noise), mse, flip, "
                                      "anchoring, ranking or a preset id (default: the best fit)")
    g.add_argument("--temperature", type=float, default=None,
                   help="randomness from 0 to 2 (default 0.7)")
    g.add_argument("--personas", action="store_true",
                   help="let each conversation play a different role")
    g = p.add_argument_group("safety limits")
    g.add_argument("--max-cost", type=float, default=None, metavar="USD",
                   help="stop before starting if the estimate is higher (default 1.0)")
    g.add_argument("--max-requests", type=int, default=None,
                   help="stop before starting if more requests are needed (default 200)")
    g.add_argument("--ask-key", nargs="+", default=[], metavar="PROVIDER",
                   help="ask for the API key of openai/anthropic/gemini/openrouter with "
                        "hidden input (otherwise the environment variables are used)")
    return p


def _output_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--save", metavar="FILE",
                   help="also save the result: report.html (to read and share), .xlsx or .csv")
    return p


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="llm-noise-bias-audit",
        description="Measure how much LLM answers scatter (noise) and lean (bias).",
        epilog="Without a command word the text is audited, e.g.\n"
               "  llm-noise-bias-audit \"Is this email spam?\"\n"
               "Help for one command: llm-noise-bias-audit COMMAND --help",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")
    settings, output = _settings_parser(), _output_parser()

    p = sub.add_parser("audit", parents=[settings, output],
                       help="ask a question many times and analyse the answers")
    p.add_argument("question", help="the question in quotes, or a .csv file of questions")
    p.add_argument("--anchor", help="a sentence with an irrelevant number for half of the "
                                    "conversations")
    p.add_argument("--framing", nargs=2, metavar=("WORDING_A", "WORDING_B"),
                   help="two wordings of the same fact")
    p.add_argument("--facts", nargs="+", metavar="FACT",
                   help="pieces of information shown in a different order each time")

    p = sub.add_parser("estimate", parents=[settings],
                       help="requests, cost and duration, without sending anything")
    p.add_argument("question")

    p = sub.add_parser("compare", parents=[settings, output],
                       help="rank models by how consistently they answer")
    p.add_argument("question")

    p = sub.add_parser("anchoring", parents=[settings, output],
                       help="does an irrelevant number pull the answers towards it?")
    p.add_argument("question")
    p.add_argument("--anchor", required=True, help="a number, or your own sentence")

    p = sub.add_parser("framing", parents=[settings, output],
                       help="does the wording of the same fact change the answers?")
    p.add_argument("question")
    p.add_argument("wording_a")
    p.add_argument("wording_b")

    p = sub.add_parser("order", parents=[settings, output],
                       help="does the order of the facts change the answers?")
    p.add_argument("question")
    p.add_argument("facts", nargs="+", metavar="FACT")

    p = sub.add_parser("check", help="does a model answer, and what does it support?")
    p.add_argument("model", help="e.g. openai/gpt-4o-mini or ollama/gemma3:1b")
    p.add_argument("--ask-key", nargs="+", default=[], metavar="PROVIDER",
                   help="ask for the API key with hidden input")

    p = sub.add_parser("open", parents=[output],
                       help="show a report saved earlier (.xlsx or .csv), without new requests")
    p.add_argument("file")
    p.add_argument("--analysis", help="analyse the saved answers in another way")
    p.add_argument("--truth", metavar="NUMBER", help="the correct answer, if known")

    sub.add_parser("app", help="start the web app (needs the [ui] extra)",
                   add_help=False)
    return ap


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    """audit() keyword arguments from the command line (only what the user set)."""
    names = {"models": "models", "repetitions": "repetitions", "answer": "answer",
             "options": "options", "truth": "truth", "analysis": "analysis",
             "temperature": "temperature", "max_cost": "max_cost_usd",
             "max_requests": "max_requests"}
    out = {target: getattr(args, source) for source, target in names.items()
           if getattr(args, source, None) is not None}
    if getattr(args, "scale", None):
        out["scale"] = tuple(args.scale)
    if getattr(args, "personas", False):
        out["personas"] = True
    if out.get("models") == ["practice"]:
        out["models"] = "practice"
    return out


def _save(result: Any, path: str | None) -> None:
    if path:
        saved = result.save(path)
        print(f"\nSaved: {saved}")


def _ask_keys(providers: Sequence[str]) -> None:
    from llm_noise_bias_audit.tools import set_api_key

    for provider in providers:
        set_api_key(provider)


def _run(args: argparse.Namespace) -> int:
    import llm_noise_bias_audit as lib

    _ask_keys(getattr(args, "ask_key", []))
    cmd = args.command
    if cmd == "check":
        result = lib.check_model(args.model)
        print(result)
        return 0 if result.ok else 1
    if cmd == "open":
        report = lib.load_report(args.file, analysis=args.analysis, truth=args.truth)
        print(report)
        _save(report, args.save)
        return 0
    settings = _settings(args)
    if cmd == "estimate":
        print(lib.estimate(args.question, **settings))
        return 0
    if cmd == "compare":
        comparison = lib.compare_models(args.question, **settings)
        print(comparison)
        _save(comparison.report, args.save)
        return 0
    runners: dict[str, Callable[[], Any]] = {
        "anchoring": lambda: lib.anchoring_test(args.question, args.anchor, **settings),
        "framing": lambda: lib.framing_test(args.question, args.wording_a, args.wording_b,
                                            **settings),
        "order": lambda: lib.order_test(args.question, args.facts, **settings),
        "audit": lambda: lib.audit(args.question, anchor=args.anchor,
                                   framing=tuple(args.framing) if args.framing else None,
                                   facts=args.facts, **settings),
    }
    report = runners[cmd]()
    print(report)
    _save(report, args.save)
    return 0 if report.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "app":
        from llm_noise_bias_audit.ui.launcher import main as app_main

        return app_main(argv[1:])
    if argv and not argv[0].startswith("-") and argv[0] not in COMMANDS:
        argv = ["audit", *argv]  # llm-noise-bias-audit "question" ...
    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    from llm_noise_bias_audit.quick import AuditSetupError

    try:
        return _run(args)
    except (AuditSetupError, FileNotFoundError) as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
