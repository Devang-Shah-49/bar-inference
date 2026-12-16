"""Aggregate saved measurements and draw the precision comparison figures."""

import argparse
from pathlib import Path

from helpers.metrics import collect
from helpers.plots import plot_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()

    collect(args.output, args.inputs)
    plot_results(args.output)


if __name__ == "__main__":
    main()
