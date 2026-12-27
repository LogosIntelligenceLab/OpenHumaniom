"""Prepare and inspect source manifests."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="python -m tools.data", description=__doc__)
    parser.add_argument("command", choices=["source"], help="Inspect and validate source manifests.")
    parser.parse_args(args[:1])
    from . import source

    return source.main(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
