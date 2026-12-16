"""WebSocket server entrypoint for Google PLE-Bench (docs/protocol.md)."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import taskbridge
from verigraph.agent import solve

if __name__ == "__main__":
    taskbridge.run(solve)
