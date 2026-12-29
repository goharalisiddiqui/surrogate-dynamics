#!/usr/bin/env python3
"""Command-line interface for the ``surrogate_dynamics`` package."""

import argparse
import sys
from typing import Callable


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared ``--config`` and ``--debug`` arguments to ``parser``."""
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        type=str,
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode",
    )


def _dispatch(prog_name: str, entry_fn: Callable[[], None], args: argparse.Namespace) -> None:
    """Invoke a runner ``main()`` entry point with a scoped ``sys.argv``."""
    original_argv = sys.argv.copy()
    try:
        sys.argv = [prog_name, "--config", args.config]
        if args.debug:
            sys.argv.append("--debug")
        entry_fn()
    finally:
        sys.argv = original_argv


def _run_train(args: argparse.Namespace) -> None:
    """Execute the model training command."""
    from surrogate_dynamics.trainer import main as train_main

    _dispatch("surrogate-dynamics-train", train_main, args)


def _run_prepare_dmod(args: argparse.Namespace) -> None:
    """Execute the datamodule preparation command."""
    from surrogate_dynamics.prepare_dmod import main as prepare_dmod_main

    _dispatch("surrogate-dynamics-prepare", prepare_dmod_main, args)


def _run_test(args: argparse.Namespace) -> None:
    """Execute the model evaluation command."""
    from collective_encoder.tester import test as ce_test

    import surrogate_dynamics  # noqa: F401

    ce_test(config_path=args.config, debug=bool(args.debug))


def _run_predict(args: argparse.Namespace) -> None:
    """Execute the autoregressive prediction rollout command."""
    from surrogate_dynamics.predictor import predict

    predict(config_path=args.config, debug=bool(args.debug))


def main_prepare_dmod() -> None:
    """Entry point for the ``surrogate-dynamics-prepare`` command."""
    parser = argparse.ArgumentParser(
        description="Prepare data module for surrogate dynamics model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_common_args(parser)
    _run_prepare_dmod(parser.parse_args())


main_prepare = main_prepare_dmod


def main_test() -> None:
    """Entry point for the ``surrogate-dynamics-test`` command."""
    parser = argparse.ArgumentParser(
        description="Test a surrogate dynamics model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_common_args(parser)
    _run_test(parser.parse_args())


def main_train() -> None:
    """Entry point for the ``surrogate-dynamics-train`` command."""
    parser = argparse.ArgumentParser(
        description="Train a surrogate dynamics model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_common_args(parser)
    _run_train(parser.parse_args())


def main_predict() -> None:
    """Entry point for the ``surrogate-dynamics-predict`` command."""
    parser = argparse.ArgumentParser(
        description="Run predictions with a surrogate dynamics model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_common_args(parser)
    _run_predict(parser.parse_args())


def main() -> None:
    """Entry point for the unified ``surrogate-dynamics`` subcommand CLI."""
    parser = argparse.ArgumentParser(
        description="Surrogate Dynamics CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    train_parser = subparsers.add_parser("train", help="Train a model")
    _add_common_args(train_parser)
    train_parser.set_defaults(func=_run_train)

    prepare_parser = subparsers.add_parser(
        "prepare", aliases=["prepare_dmod"], help="Prepare data module"
    )
    _add_common_args(prepare_parser)
    prepare_parser.set_defaults(func=_run_prepare_dmod)

    parser_test = subparsers.add_parser("test", help="Test a model")
    _add_common_args(parser_test)
    parser_test.set_defaults(func=_run_test)

    predict_parser = subparsers.add_parser("predict", help="Run predictions")
    _add_common_args(predict_parser)
    predict_parser.set_defaults(func=_run_predict)

    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
