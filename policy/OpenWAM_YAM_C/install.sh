#!/usr/bin/env bash
set -euo pipefail
# Run only in a NEW model environment. No editable personal-directory installation.
: "${PYTHON:?Set PYTHON to the dedicated model environment interpreter}"
: "${OPENWAM_ROOT:?Set OPENWAM_ROOT to the external source checkout}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
commit=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' "$here/source_ref.json")
if [[ ! -d "$OPENWAM_ROOT" ]]; then
  url=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["repository"] or "")' "$here/source_ref.json")
  [[ -n "$url" ]] || { echo 'Owner must provide a model repository URL before fetching.' >&2; exit 2; }
  git clone --no-checkout "$url" "$OPENWAM_ROOT"
  git -C "$OPENWAM_ROOT" checkout --detach "$commit"
fi
[[ $(git -C "$OPENWAM_ROOT" rev-parse HEAD) == "$commit" ]]
[[ -z $(git -C "$OPENWAM_ROOT" status --porcelain) ]]
"$PYTHON" -m pip install "$OPENWAM_ROOT"
"$PYTHON" -m pip install "$(cd "$here/../.." && pwd)" mujoco
