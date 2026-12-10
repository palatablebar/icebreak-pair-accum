"""Module entrypoint allowing `python3 -m icebreak_pair_accum` execution."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main


def resolve_default_args(argv: Sequence[str] | None = None) -> list[str]:
    """Resolve CLI arguments or fall back to environment-configured default mode."""
    if argv is not None:
        return list(argv)
    if len(sys.argv) > 1:
        return list(sys.argv[1:])
    default_cmd = os.environ.get("ICEBREAK_DEFAULT_CMD", "demo").strip() or "demo"
    if default_cmd == "serve":
        host = os.environ.get("ICEBREAK_HOST", "0.0.0.0")
        port = os.environ.get("ICEBREAK_PORT", "8000")
        db_path = os.environ.get("ICEBREAK_DB", ":memory:")
        return ["serve", "--host", host, "--port", port, "--db", db_path]
    return [default_cmd]


def entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke CLI main with normalized arguments."""
    args = resolve_default_args(argv)
    return main(args)


if __name__ == "__main__":
    raise SystemExit(entrypoint())
