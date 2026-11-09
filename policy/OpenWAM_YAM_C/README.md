# OpenWAM_YAM_C — YAMFT inference-only adapter

Supports **`env_cfg_type=yam`, `action_type=ee`, one serial environment**.
This is a separate variant: `policy/OpenWAM` and its ARX X5 mapping are unchanged.
No Web, simulator rollout, training, feedback collection or physical execute loop
is included. This is not a leaderboard-ready submission. Training code remains
in the separately maintained experiment project; no training-release date is
promised by this adapter.

YAM dimensions are supplied by the parent workspace, as in the RhOSPolicy
Pi0.5 integration. `configs/policies/xpolicylab_openwam_yam_c.yaml` declares
`metadata.robot_action_dims`; `Workspace.materialize_policy()` applies it to an
isolated runtime copy and generates the sibling `env_cfg/` files read by the
shared helpers. The tracked `utils/robot/_robot_info.json` needs no YAM entry for
this inference-only adapter. Launch through the RhOSPolicy `serve` entry below.

## Installation

The implementation is in an external OpenWAM checkout, not an editable install
or nested submodule. `source_ref.json` fixes the **full deployment commit** and
records the training-compatible base. The published model repository is
`C-9-shen/OpenWAM_YAM`; `source_ref.json` contains its clone URL. If
`OPENWAM_ROOT` does not exist, `install.sh` clones that repository and checks out
the pinned commit. An existing checkout must already be clean and at that commit.
Do not use upstream `main`.

Create a **new** compatible model environment using the upstream recipe (the
pinned model declares Python >=3.10). Keep the RhOSPolicy client in its separate
Python 3.11 environment. You may clone existing compatible dependencies into the
new environment, then replace any editable OpenWAM installation with the pinned
source. Never change an active training environment. Then:

```bash
PYTHON=/path/to/model-env/bin/python \
OPENWAM_ROOT=/path/to/clean/pinned/OpenWAM \
  bash policy/OpenWAM_YAM_C/install.sh
```

This performs noneditable installs of the explicit model source, XPolicyLab
protocol dependencies and MuJoCo. Existing compatible resources can be reused;
large weights stay outside Git. Every deployment checks that `openwam_root` is
clean and at the pin, and refuses another already-imported OpenWAM copy.

## Data Processing / Training

Not supported here; `process_data.sh` and `train.sh` are intentionally absent.
There is no LeRobot conversion or MCAP reader in this adapter. Use the existing
YAMFT release, original task prompt and training camera formatter. Never
substitute a Foundation actor or a different task. Initial task:
`TASK-YAM-0001`, run `yam_c_ft_4tasks_20261103_mmapfix`, original instruction
`Hit the ball with claws to score a goal`.

## Checkpoint layout and configuration

`model_path` points to `release.json` (or its directory); it resolves through
XPolicyLab's shared checkpoint resolver. The relocatable manifest schema is
specified in the model checkout's `docs/yam_deployment.md`. Formal release needs
final `checkpoint_step_48000.safetensors` (48000 micro-steps / 6000 optimizer
updates), saved config, normalization, tokenizer, model/completion/source
records, and matching committee weights/provenance. Schema 1 uses the legacy
`committee/metadata.json`. Schema 2 supports the 2026-11-09 trajectory-scaling
head (1020 features, hidden [256,128]) and links the original scoring metadata,
protocols, selection and completion separately; see the model bundle documentation.
This gate also applies to `actor_only`. Optimizer state is not deployed.
Do not fabricate missing completion records.

Copy RhOSPolicy's `configs/deployments/openwam_yam_c.example.yaml` into a local
untracked configuration. Like Pi0.5, the parent resolves `openwam_root`,
`model_python`, `release`, `eef_model`, `output_dir` relative to its repository
root, or accepts explicit absolute machine-local values. `deploy.yml` itself has no personal
paths. `eef_model` must match the numerical training FK fixture (arm_base/grasp).
The parent copies this adapter and shared protocol helpers into its runtime,
then applies the YAM dimension overlay and single-env config. Other policy trees
are excluded. Client URL derives from `host`/`port`; a legacy explicit URL must
match. The selected model interpreter retains its venv symlink.

Fill the local configuration's `resources` mapping with this machine's actor,
head and record locations, then run the CPU-only
`scripts/openwam-yam link-resources --config LOCAL.yaml` through the client
interpreter. The default release is
`checkpoints/openwam_yam/TASK-YAM-0001/release.json` in the parent workspace.
Only leaf resources (`actor`, `committee`, individual JSON records) are linked;
classification containers remain ordinary directories. Re-running after changing
the local resource targets rebinds links without changing training provenance.
The parent passes the resulting manifest to `model_path`, using the same shared
checkpoint resolver as Pi0.5. No checkpoint storage path is hard-coded in the adapter.

Model-specific keys in `deploy.yml`:

| Key | Meaning |
| --- | --- |
| `openwam_root` | Clean external checkout at `source_ref.json` commit |
| `model_path` | Local release manifest / directory with leaf resource links |
| `eef_model` | Training-equivalent YAM MuJoCo XML |
| `diagnostics_dir` | Full candidates, scores, selected output and timings |
| `run` | Exact release run, not a model filename alias |
| `mode` | `actor_only`, `C0`, or `C1-demo` |

## Offline / shadow and GPU management

Use RhOSPolicy's `scripts/openwam-yam doctor / serve / offline / shadow`; full
commands, snapshot schema and deadlines are in `docs/openwam_yam_c.md` there.
`serve` validates resources before touching gpuq, then submits **one GPU**, an
explicit model interpreter and working directory. The workload stays foreground;
logical `cuda:0` uses the allocation without overwriting `CUDA_VISIBLE_DEVICES`.

`eval.sh` retains the standard ten-argument contract but always refuses the
unsupported execute loop. The required split-launch script names are present,
but intentionally use the parent CLI arguments instead of physical-GPU-ID /
benchmark positional arguments:

```bash
export RHOSPOLICY_ROOT=/path/to/RhOSPolicy
export CLIENT_PYTHON=/path/to/client-env/bin/python
bash policy/OpenWAM_YAM_C/setup_eval_policy_server.sh --config /path/to/local.yaml
bash policy/OpenWAM_YAM_C/setup_eval_env_client.sh \
  --config /path/to/local.yaml --snapshots /path/to/acquisition-snapshots --limit 1
```

The first goes through gpuq; the second is CPU-only, read-only shadow. Neither
starts a hardware daemon or writes joint targets. Debug simulator closed-loop
evaluation is deliberately unavailable, not a passed test.

## Contract / limitations

- Standard qpos14 + three decoded **RGB** cameras; no adapter-side image decode
  or color swap. FK → physical EEF20. Same training prompt formatter and
  320×384 multiview layout. No ARX calibration or duplicate left/right swap.
- Output: 32 standard dictionaries, each with `left_ee_pose`, `right_ee_pose`
  (`xyz+wxyz`) and `*_ee_joint_state` (absolute grippers in [0,1]). Poses remain
  in each `arm_base`, end effector `grasp`, 30 Hz. Not Pi0.5 relative EEF14.
- C modes freeze four 32-step candidates (42–45); fixed-action video seed42;
  C0 still computes predictions/scores and chooses0; C1-demo uses three-head
  within-pool standardization, mean aggregation and first-index ties.
- The trajectory-scaling head was evaluated on different video noise for the
  same actions. Its use across actor action candidates is exploratory; report.json
  metrics are not evidence of deployed action-ranking or robot success.
- Fixed-action normalization preserves the experimental
  `action_inner.normalize(raw)` call, including its directional state-statistics
  behavior. The deployment-only action-statistics change was reverted to keep
  the old comparison protocol. CPU helper parity is checked; real actor/committee
  compatibility and full C-group GPU parity remain release gates.
- Reset clears observation/request/cache state but never changes fixed seeds.
  Server identity binds the task/run/mode/resources/source/frame/frequency;
  diagnostics are request-associated files, not a control extension.
- TASK-YAM-0001 final actor, committee and completion records were bound on
  2026-11-05. RhOSPolicy's local CPU doctor passed source/FK/config/statistics and
  actor/committee metadata checks. Training provenance records the documented
  local-resume base plus its saved uncommitted repair, rather than claiming a
  clean final training commit. Real GPU inference and hardware validation were
  skipped by request. CPU preflight and fake-model protocol tests do not establish
  weight-load compatibility, model quality, latency, hardware safety or success rate.

## Checks

```bash
bash -n policy/OpenWAM_YAM_C/*.sh
python -m py_compile policy/OpenWAM_YAM_C/model.py policy/OpenWAM_YAM_C/deploy.py
# In RhOSPolicy, using a compatible CPU client environment and explicit model source:
PYTHONPATH=/path/to/pinned/OpenWAM:/path/to/RhOSPolicy \
  /path/to/client-env/bin/python -m pytest -q tests/test_openwam_yam.py
```

Model tests are `tests/yam/test_deployment.py` in the model repository. No
checkpoint, environment, credentials, long logs or new hashes belong in Git.
