#!/usr/bin/env bash
set -euo pipefail
# Standard eval.sh positional contract retained; execution is intentionally unavailable.
if [[ $# != 10 ]]; then
  echo 'Expected: bench_name task_name ckpt_name env_cfg_type action_type seed policy_gpu_id env_gpu_id policy_env eval_env' >&2
fi
echo 'This milestone has no execution workflow. Use RhOSPolicy scripts/openwam-yam offline or shadow.' >&2
exit 2
