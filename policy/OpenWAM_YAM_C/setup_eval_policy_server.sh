#!/usr/bin/env bash
set -euo pipefail
# Deliberately not the generic physical-GPU-ID launcher. The parent owns gpuq.
: "${RHOSPOLICY_ROOT:?Set RHOSPOLICY_ROOT to the RhOSPolicy checkout}"
: "${CLIENT_PYTHON:?Set CLIENT_PYTHON to the explicit deployment/client interpreter}"
exec "$CLIENT_PYTHON" "$RHOSPOLICY_ROOT/scripts/openwam-yam" serve "$@"
