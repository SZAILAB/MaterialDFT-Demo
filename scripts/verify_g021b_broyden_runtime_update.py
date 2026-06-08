#!/usr/bin/env python3
"""A.1 Broyden runtime update placeholder.

The previous verifier encoded residual-history runtime details directly.  That
surface has been removed pending a clean-room implementation from public
algorithmic sources.
"""

from __future__ import annotations


def main() -> int:
    print("A.1 Broyden runtime update is not implemented.")
    print(
        "A future verifier should exercise a clean-room residual-history update "
        "without embedding implementation-specific runtime parameters."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
