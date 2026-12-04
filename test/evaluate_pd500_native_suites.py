"""VALIDATION_SIM: run the declared Native suites within one GPU allocation."""

import argparse
from pathlib import Path

import torch

from evaluate_history_policy import cases, native

COMBINED = ("stop", "forward_nominal", "reverse_high", "left_turn_stop", "combined")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--physics-hz", type=int, choices=(1000, 2000, 4000), required=True)
    parser.add_argument("--suite", choices=("representative", "edge", "combined"), action="append", required=True)
    args = parser.parse_args()
    if len(set(args.suite)) != len(args.suite):
        parser.error("Each requested suite may appear once")
    with torch.inference_mode():
        for suite in args.suite:
            names = COMBINED if suite == "combined" else cases()[1][suite]
            native(args.output / suite, args.checkpoint, names, args.initial, 84379,
                   "combined" if suite == "combined" else None,
                   64 if suite == "combined" else 1, args.physics_hz)


if __name__ == "__main__":
    main()
