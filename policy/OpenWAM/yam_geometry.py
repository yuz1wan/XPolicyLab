"""FK extracted from RhOSPolicy deployment_assets/yam_eef/kinematics/yam_kinematics.py.
Numerically identical arm-base/grasp transforms; no file digests or MCAP imports.
Source: OpenWAM_YAM openwam/yam/geometry.py, commit 7ec7af2.
Original FK: RhOSPolicy deployment_assets/yam_eef/kinematics/yam_kinematics.py.
Model and licenses are supplied by the parent deployment_assets/yam_eef directory.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

YAM_ARMS = ("left", "right")
YAM_JOINT_COUNT = 6
YAM_EEF_SITES = ("tcp", "grasp")


@dataclass(frozen=True, slots=True)
class YAMArmModel:
    side: str
    joint_ids: tuple[int, ...]
    qpos_addresses: tuple[int, ...]
    dof_addresses: tuple[int, ...]
    site_ids: dict[str, int]
    base_body_id: int


class YAMKinematics:
    """Training-equivalent FK using the exact MuJoCo station model."""

    def __init__(self, model_path: str | Path, *, site: str = "grasp") -> None:
        try:
            import mujoco
        except ImportError as error:  # pragma: no cover - optional dependency guard
            raise RuntimeError("YAM kinematics requires MuJoCo in the dedicated deployment environment") from error
        path = Path(model_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"YAM MuJoCo model not found: {path}")
        if site not in YAM_EEF_SITES:
            raise ValueError(f"site must be one of {YAM_EEF_SITES}")
        self.mujoco = mujoco
        self.model_path = path
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.site = site
        self.arms = {side: self._resolve_arm(side) for side in YAM_ARMS}

    def _named_id(self, object_type: object, name: str) -> int:
        identifier = int(self.mujoco.mj_name2id(self.model, object_type, name))
        if identifier < 0:
            raise ValueError(f"MuJoCo model is missing required object: {name}")
        return identifier

    def _resolve_arm(self, side: str) -> YAMArmModel:
        joint_ids = tuple(
            self._named_id(self.mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{index}")
            for index in range(1, YAM_JOINT_COUNT + 1)
        )
        return YAMArmModel(
            side=side,
            joint_ids=joint_ids,
            qpos_addresses=tuple(int(self.model.jnt_qposadr[index]) for index in joint_ids),
            dof_addresses=tuple(int(self.model.jnt_dofadr[index]) for index in joint_ids),
            site_ids={
                name: self._named_id(self.mujoco.mjtObj.mjOBJ_SITE, f"{side}_{name}_site") for name in YAM_EEF_SITES
            },
            base_body_id=self._named_id(self.mujoco.mjtObj.mjOBJ_BODY, f"{side}_arm"),
        )

    def _set_joints(self, side: str, joints: np.ndarray) -> YAMArmModel:
        arm = self.arms[side]
        values = np.asarray(joints, dtype=np.float64)
        if values.shape != (YAM_JOINT_COUNT,) or not np.isfinite(values).all():
            raise ValueError("joints must contain six finite radians")
        self.data.qpos[list(arm.qpos_addresses)] = values
        self.mujoco.mj_kinematics(self.model, self.data)
        self.mujoco.mj_comPos(self.model, self.data)
        return arm

    def forward(self, side: str, joints: np.ndarray, *, site: str | None = None, frame: str = "world") -> np.ndarray:
        """Return world- or arm-base-frame pose as a 4x4 transform."""

        arm = self._set_joints(side, joints)
        site_name = self.site if site is None else site
        if site_name not in arm.site_ids:
            raise ValueError(f"unknown EEF site: {site_name}")
        site_id = arm.site_ids[site_name]
        transform = np.eye(4)
        transform[:3, :3] = self.data.site_xmat[site_id].reshape(3, 3)
        transform[:3, 3] = self.data.site_xpos[site_id]
        if frame == "world":
            return transform
        if frame != "arm_base":
            raise ValueError("frame must be 'world' or 'arm_base'")
        base = np.eye(4)
        base[:3, :3] = self.data.xmat[arm.base_body_id].reshape(3, 3)
        base[:3, 3] = self.data.xpos[arm.base_body_id]
        return np.linalg.inv(base) @ transform

    def forward_bimanual_many(
        self,
        joints: np.ndarray,
        *,
        site: str | None = None,
        frame: str = "world",
    ) -> np.ndarray:
        """Evaluate paired left/right joints with one MuJoCo kinematics pass per row."""

        values = np.asarray(joints, dtype=np.float64)
        if values.ndim != 3 or values.shape[1:] != (2, YAM_JOINT_COUNT):
            raise ValueError("bimanual joints must have shape [N,2,6]")
        if not np.isfinite(values).all():
            raise ValueError("bimanual joints must be finite")
        if frame not in {"world", "arm_base"}:
            raise ValueError("frame must be 'world' or 'arm_base'")
        site_name = self.site if site is None else site
        if any(site_name not in self.arms[side].site_ids for side in YAM_ARMS):
            raise ValueError(f"unknown EEF site: {site_name}")
        transforms = np.empty((len(values), 2, 4, 4), dtype=np.float64)
        for row_index, row in enumerate(values):
            for arm_index, side in enumerate(YAM_ARMS):
                arm = self.arms[side]
                self.data.qpos[list(arm.qpos_addresses)] = row[arm_index]
            self.mujoco.mj_kinematics(self.model, self.data)
            self.mujoco.mj_comPos(self.model, self.data)
            for arm_index, side in enumerate(YAM_ARMS):
                arm = self.arms[side]
                site_id = arm.site_ids[site_name]
                rotation = self.data.site_xmat[site_id].reshape(3, 3)
                position = self.data.site_xpos[site_id]
                if frame == "arm_base":
                    base_rotation = self.data.xmat[arm.base_body_id].reshape(3, 3)
                    base_position = self.data.xpos[arm.base_body_id]
                    rotation = base_rotation.T @ rotation
                    position = base_rotation.T @ (position - base_position)
                transforms[row_index, arm_index] = np.eye(4)
                transforms[row_index, arm_index, :3, :3] = rotation
                transforms[row_index, arm_index, :3, 3] = position
        return transforms


def qpos_to_eef20(kinematics, qpos):
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.shape != (14,) or not np.isfinite(qpos).all():
        raise ValueError("YAM qpos must be finite (14,)")
    if np.any((qpos[[6, 13]] < 0) | (qpos[[6, 13]] > 1)):
        raise ValueError("Absolute grippers must be in [0,1]")
    poses = kinematics.forward_bimanual_many(np.stack((qpos[:6], qpos[7:13]))[None], frame="arm_base")[0]
    return np.concatenate(
        [np.concatenate((poses[a, :3, 3], poses[a, :3, 0], poses[a, :3, 1], [qpos[7 * a + 6]])) for a in range(2)]
    ).astype(np.float32)


def validate_eef20(value, *, horizon=None):
    value = np.array(value, dtype=np.float64, copy=True)
    if value.ndim != 2 or value.shape[1] != 20 or not len(value):
        raise ValueError("Absolute EEF20 must have shape (T,20)")
    if horizon is not None and len(value) != horizon:
        raise ValueError(f"Expected {horizon} actions, got {len(value)}")
    if not np.isfinite(value).all():
        raise ValueError("Non-finite EEF20")
    if np.any((value[:, [9, 19]] < 0) | (value[:, [9, 19]] > 1)):
        raise ValueError("Absolute grippers must be in [0,1]")
    for offset in (0, 10):
        x, y = value[:, offset + 3 : offset + 6], value[:, offset + 6 : offset + 9]
        norms = np.linalg.norm(x, axis=1)
        if np.any(norms < 1e-8):
            raise ValueError("Degenerate rot6d first column")
        x = x / norms[:, None]
        if np.any(np.linalg.norm(y - (x * y).sum(1, keepdims=True) * x, axis=1) < 1e-8):
            raise ValueError("Degenerate rot6d second column")
    return value


def eef20_to_actions(value):
    """Training rot6d columns -> proper rotation -> xyz,wxyz EE dictionaries.

    The continuous model output is Gram-Schmidt projected as in the original
    OpenWAM EEF20 decoder. Degenerate vectors are rejected, never substituted.
    """
    from scipy.spatial.transform import Rotation

    value = validate_eef20(value)
    result = [dict() for _ in value]
    for side, offset in (("left", 0), ("right", 10)):
        x, y = value[:, offset + 3 : offset + 6], value[:, offset + 6 : offset + 9]
        nx = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(nx < 1e-8):
            raise ValueError("Degenerate rot6d first column")
        x = x / nx
        y = y - (x * y).sum(1, keepdims=True) * x
        ny = np.linalg.norm(y, axis=1, keepdims=True)
        if np.any(ny < 1e-8):
            raise ValueError("Degenerate rot6d second column")
        y = y / ny
        quat = Rotation.from_matrix(np.stack((x, y, np.cross(x, y)), axis=-1)).as_quat()
        for t, row in enumerate(value):
            result[t][side + "_ee_pose"] = np.concatenate((row[offset : offset + 3], quat[t, [3, 0, 1, 2]]))
            result[t][side + "_ee_joint_state"] = row[offset + 9 : offset + 10].copy()
    return result


def validate_fk(kinematics, fixture):
    """Check the configured XML against versioned training FK cases, without digests."""
    import json

    fixture = json.loads(Path(fixture).read_text())
    joints = np.array([c["joint_positions_rad"] for c in fixture["cases"]])
    expected = np.array([c["grasp_in_arm_base_4x4"] for c in fixture["cases"]])
    actual = kinematics.forward_bimanual_many(joints, frame="arm_base")
    if not np.allclose(actual, expected, atol=1e-9, rtol=0):
        raise ValueError("Configured FK model differs from the recorded YAM training fixture")
