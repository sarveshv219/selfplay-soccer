"""Dribble state bank for distributional skill chaining (paper §III-C).

An entry is one robot-ball state from a frozen dribble rollout, stored in the
robot's *heading frame* (yaw removed), so it can be restored at any sampled
world position and yaw (paper eq. 8, s0 = T_xi(b_i)):

  joint_pos, joint_vel (J)   as recorded
  base_z (1)                 pelvis height, world z
  base_quat_h (4)            pelvis orientation with its yaw removed (w, x, y, z)
  base_lin_vel_h (3)         pelvis linear velocity, heading frame
  base_ang_vel_h (3)         pelvis angular velocity, heading frame
  ball_pos_h (3)             ball xy relative to the pelvis in the heading frame; z is world z
  ball_lin_vel_h (3), ball_ang_vel_h (3)

``to_heading_frame`` and ``from_heading_frame`` are exact inverses for any
target xy and yaw (tests/test_strike.py). The bank file is a dict of these
tensors plus ``meta`` (provenance), written by ``joga-collect-bank``.
"""

from __future__ import annotations

from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul, yaw_quat

from joga.core.paths import DATA_ROOT

__all__ = ["BANK_FIELDS", "DEFAULT_BANK", "from_heading_frame", "load_bank", "to_heading_frame"]

BANK_FIELDS = ("joint_pos", "joint_vel", "base_z", "base_quat_h", "base_lin_vel_h",
               "base_ang_vel_h", "ball_pos_h", "ball_lin_vel_h", "ball_ang_vel_h")

DEFAULT_BANK = DATA_ROOT / "state_bank" / "dribble.pt"


def _yaw_only(yaw: torch.Tensor) -> torch.Tensor:
    q = torch.zeros(len(yaw), 4, device=yaw.device, dtype=yaw.dtype)
    q[:, 0] = torch.cos(yaw / 2)
    q[:, 3] = torch.sin(yaw / 2)
    return q


def to_heading_frame(base_pos: torch.Tensor, base_quat: torch.Tensor, base_lin_vel: torch.Tensor,
                     base_ang_vel: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor,
                     ball_pos: torch.Tensor, ball_lin_vel: torch.Tensor,
                     ball_ang_vel: torch.Tensor) -> dict[str, torch.Tensor]:
    """World-frame state (all velocities world frame) -> bank entries."""
    qy = yaw_quat(base_quat)
    qy_inv = qy * torch.tensor([1.0, -1.0, -1.0, -1.0], device=qy.device)
    rel = ball_pos - base_pos
    rel[:, 2] = 0.0
    ball_pos_h = quat_apply_inverse(qy, rel)
    ball_pos_h[:, 2] = ball_pos[:, 2]
    return {
        "joint_pos": joint_pos.clone(),
        "joint_vel": joint_vel.clone(),
        "base_z": base_pos[:, 2:3].clone(),
        "base_quat_h": quat_mul(qy_inv, base_quat),
        "base_lin_vel_h": quat_apply_inverse(qy, base_lin_vel),
        "base_ang_vel_h": quat_apply_inverse(qy, base_ang_vel),
        "ball_pos_h": ball_pos_h,
        "ball_lin_vel_h": quat_apply_inverse(qy, ball_lin_vel),
        "ball_ang_vel_h": quat_apply_inverse(qy, ball_ang_vel),
    }


def from_heading_frame(entry: dict[str, torch.Tensor], xy: torch.Tensor,
                       yaw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Bank entries placed at world ``xy`` (B, 2) with heading ``yaw`` (B,) ->
    ``robot_root`` (B, 13), ``joint_pos``, ``joint_vel``, ``ball_root`` (B, 13),
    world frame, in mjlab's ``write_root_state_to_sim`` layout."""
    qy = _yaw_only(yaw)
    n = len(yaw)
    base_pos = torch.zeros(n, 3, device=yaw.device, dtype=yaw.dtype)
    base_pos[:, :2] = xy
    base_pos[:, 2] = entry["base_z"][:, 0]
    rel = entry["ball_pos_h"].clone()
    rel[:, 2] = 0.0
    ball_pos = base_pos + quat_apply(qy, rel)
    ball_pos[:, 2] = entry["ball_pos_h"][:, 2]
    ball_quat = torch.zeros(n, 4, device=yaw.device, dtype=yaw.dtype)
    ball_quat[:, 0] = 1.0
    robot_root = torch.cat([base_pos, quat_mul(qy, entry["base_quat_h"]),
                            quat_apply(qy, entry["base_lin_vel_h"]),
                            quat_apply(qy, entry["base_ang_vel_h"])], dim=1)
    ball_root = torch.cat([ball_pos, ball_quat, quat_apply(qy, entry["ball_lin_vel_h"]),
                           quat_apply(qy, entry["ball_ang_vel_h"])], dim=1)
    return {"robot_root": robot_root, "joint_pos": entry["joint_pos"],
            "joint_vel": entry["joint_vel"], "ball_root": ball_root}


def load_bank(path: Path | str, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """The bank's tensors on ``device`` (``meta`` dropped). Raises
    FileNotFoundError when absent, which skips the task's registration."""
    raw = torch.load(Path(path), map_location=device, weights_only=True)
    missing = set(BANK_FIELDS) - raw.keys()
    if missing:
        raise KeyError(f"state bank {path} lacks {sorted(missing)}")
    return {k: raw[k].to(device=device, dtype=torch.float32) for k in BANK_FIELDS}
