"""Allow ``python -m ume`` to reach the command line interface."""

from ume.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
