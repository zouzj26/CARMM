"""Aggregate five matched seed results using population standard deviation."""

import argparse
import json

from utils import summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs=5, help="result.json files for seeds 0, 1, 2, 3 and 4")
    args = parser.parse_args()
    print(json.dumps(summarize(args.results), indent=2))
