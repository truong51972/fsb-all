"""Run from MLE501 with python -m exhaustive_search.runner [--mode full]."""

import argparse

from .data import integrate, partition, read_tables
from .search import execute

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["six", "staged", "full"], default="six")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    tables = read_tables()
    execute(*partition(integrate(tables), tables), mode=args.mode, jobs=args.jobs)
