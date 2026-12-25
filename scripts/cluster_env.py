"""Shared SSH-to-cluster configuration, loaded from the project .env file.

All deploy/maintenance scripts under scripts/ import HOST/USER/PWD/POD from
here instead of hardcoding them. Edit values in the top-level `.env`.

Environment variables:
    CLUSTER_SSH_HOST       — bastion/jump host (default: 10.255.11.254)
    CLUSTER_SSH_USER       — SSH username
    CLUSTER_SSH_PASSWORD   — SSH password
    CLUSTER_POD            — current Kubernetes pod name
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Load the project .env (one level up from scripts/) regardless of CWD.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(_PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass


def _require(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        print(
            f"ERROR: environment variable {name} is not set. "
            f"Add it to {_PROJECT_ROOT / '.env'} or export it in your shell.",
            file=sys.stderr,
        )
        sys.exit(2)
    return val


HOST = os.getenv("CLUSTER_SSH_HOST", "10.255.11.254")
USER = _require("CLUSTER_SSH_USER")
PWD = _require("CLUSTER_SSH_PASSWORD")
POD = os.getenv("CLUSTER_POD", "")
