#!/usr/bin/env bash
set -euo pipefail
# Read-only snapshot consumer, never the generic simulator/robot execute loop.
: "${RHOSPOLICY_ROOT:?Set RHOSPOLICY_ROOT to the RhOSPolicy checkout}"
: "${CLIENT_PYTHON:?Set CLIENT_PYTHON to the Python 3.11+ robot client interpreter}"
exec "$CLIENT_PYTHON" "$RHOSPOLICY_ROOT/scripts/openwam-yam" shadow "$@"
