"""Offline replay requires only the standard library."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    from cone_eval.custody import replay

    parser = argparse.ArgumentParser()
    parser.add_argument("--registry-commitment")
    replay(HERE, parser.parse_args().registry_commitment)
