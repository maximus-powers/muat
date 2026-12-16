"""Single-use scoring after explicit approval of a specific development freeze."""

import argparse

from freeze import authorize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unseal-confirmed", action="store_true", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    frozen = authorize(args.unseal_confirmed, args.manifest_sha256)
    from evaluation import evaluate

    evaluate(frozen, args.manifest_sha256)


if __name__ == "__main__":
    main()
