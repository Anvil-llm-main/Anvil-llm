"""Test-only launcher: like `uvicorn backend.main:app`, but trusts a throwaway licence key.

Used by tests that need a Pro install in a subprocess. Not part of the product.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.licensing import keys  # noqa: E402

if os.environ.get("ANVIL_TEST_PUBKEY"):
    keys.PUBLIC_KEYS_HEX = (os.environ["ANVIL_TEST_PUBKEY"],)
if os.environ.get("ANVIL_TEST_MACHINE_ID"):
    _mid = os.environ["ANVIL_TEST_MACHINE_ID"]
    keys.platform_machine_id = lambda: _mid

import uvicorn  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--log-level", default="warning")
args = parser.parse_args()
uvicorn.run("backend.main:app", host=args.host, port=args.port, log_level=args.log_level)
