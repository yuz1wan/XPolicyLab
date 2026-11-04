"""Thin YAM adapter. All model/scoring logic lives in the pinned external repo."""

import copy
import importlib.util
import json
import uuid
from pathlib import Path

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_batch_size, get_robot_action_dim_info

POLICY_DIR = Path(__file__).resolve().parent
CAMERAS = {"main": "cam_head", "left": "cam_left_wrist", "right": "cam_right_wrist"}


def load_source(root):
    if not root:
        raise ValueError("openwam_root must explicitly name the pinned external checkout")
    root = Path(root).expanduser().resolve(strict=True)
    reference = json.loads((POLICY_DIR / "source_ref.json").read_text())
    spec = importlib.util.spec_from_file_location(
        "yam_source_check", root / "openwam/yam/source.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.require_source(root, reference["commit"]), reference


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        if model_cfg.get("policy_name") != "OpenWAM_YAM_C" or model_cfg.get("action_type") != "ee":
            raise ValueError("OpenWAM_YAM_C requires action_type=ee")
        env = model_cfg["env_cfg_type"]
        if env != "yam":
            raise ValueError("Only the YAM environment is supported (not ARX X5)")
        dimensions = get_robot_action_dim_info(env)
        if (
            dimensions["arm_dim"] != [6, 6]
            or dimensions["ee_dim"] != [1, 1]
            or get_batch_size(env) != 1
        ):
            raise ValueError("YAM dual-arm 6+1 and a single environment required")
        self.openwam_root, reference = load_source(model_cfg.get("openwam_root"))
        from openwam.yam.geometry import YAMKinematics, validate_fk
        from openwam.yam.runtime import Deployment

        bundle = resolve_checkpoint_root(
            model_cfg, POLICY_DIR / "checkpoints", policy_dir=POLICY_DIR
        )
        if bundle.is_dir():
            bundle = bundle / "release.json"
        self.kinematics = YAMKinematics(model_cfg["eef_model"], site="grasp")
        validate_fk(self.kinematics)
        self.model = Deployment(
            bundle,
            task=model_cfg["task_name"],
            run=model_cfg["run"],
            mode=model_cfg["mode"],
            device="cuda:0",
        )
        self.deployment_identity = dict(
            self.model.identity,
            model_repository=reference["repository"],
            model_commit=reference["commit"],
            kinematics_model=str(self.kinematics.model_path),
        )
        self.diagnostics_dir = Path(model_cfg["diagnostics_dir"]).expanduser()
        self.reset()

    def update_obs(self, obs):
        state = obs["state"]
        keys = (
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
        )
        fields = [np.asarray(state[k], dtype=np.float64) for k in keys]
        if [a.shape for a in fields] != [(6,), (1,), (6,), (1,)]:
            raise ValueError("Standard YAM qpos14 fields required")
        instruction = obs.get("instruction", obs.get("instructions"))
        if not isinstance(instruction, str) or instruction != self.model.prompt:
            raise ValueError("Observation instruction differs from the saved training task")
        from openwam.yam.geometry import qpos_to_eef20

        proprio = qpos_to_eef20(self.kinematics, np.concatenate(fields))
        images = {
            camera: np.array(obs["vision"][key]["color"], copy=True)
            for camera, key in CAMERAS.items()
        }
        request_id = obs.get("request_id", uuid.uuid4().hex)
        if (
            not isinstance(request_id, str)
            or len(request_id) != 32
            or any(c not in "0123456789abcdef" for c in request_id)
        ):
            raise ValueError("request_id must be a 32-character hexadecimal identifier")
        self._observation = (images, proprio, instruction, request_id)

    def get_action(self):
        if self._observation is None:
            raise ValueError("A fresh observation is required after reset / each inference")
        from openwam.yam.geometry import eef20_to_actions
        from openwam.yam.runtime import save_diagnostics

        observation, self._observation = self._observation, None
        actions, candidates, diagnostic = self.model.infer(*observation[:3])
        request_id = observation[3]
        diagnostic.update(request_id=request_id, identity=copy.deepcopy(self.deployment_identity))
        save_diagnostics(self.diagnostics_dir, request_id, candidates, actions, diagnostic)
        self._diagnostic = diagnostic
        return eef20_to_actions(actions)  # Full 32 steps, xyz+wxyz, absolute grippers.

    def get_last_diagnostics(self):
        return copy.deepcopy(self._diagnostic)

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("Only serial single-environment inference is supported")
        obs = obs_list[0]
        self.update_obs(obs)
        self._env_index = int(obs.get("env_idx", 0))

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and list(env_idx_list) != [self._env_index]:
            raise ValueError("Environment indices must match the one stored observation")
        return [self.get_action()]

    def reset(self):
        self._observation, self._diagnostic, self._env_index = None, None, 0
        self.model.reset()  # Fixed seeds do not depend on episode or request counters.
