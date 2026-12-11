# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-PyTorch analytical FK and 3D Plücker camera-ray embeddings for the SO-101 wrist camera.

All kinematic parameters are extracted directly from
``src/lerobot/envs/so101_assets/so101_robot_wristcam.xml`` so this module has **zero MuJoCo runtime
dependency** and executes identically on GPU, CPU, and physical SO-101 hardware (``shabby``).

Conventions:
  - Input ``joint_pos_deg`` uses LeRobot SO-101 physical units: arm joints ``0..4``
    (``shoulder_pan``, ``shoulder_lift``, ``elbow_flex``, ``wrist_flex``, ``wrist_roll``) in
    degrees, matching ``lerobot_to_mujoco_qpos`` (exact ``deg2rad`` mapping on joints ``0..4``).
    Joint 5 (gripper jaw) does not affect ``wrist_cam``, which is rigidly mounted on the
    ``gripper`` link.
  - Camera pose ``(cam_pos, cam_rot)`` is returned in the SO-101 ``base`` (world) frame following
    MuJoCo's camera convention: ``+X`` right, ``+Y`` up, ``-Z`` optical viewing axis.
  - Plücker ray coordinates for each visual patch token are ``(d, o x d)`` in ``R^6`` where
    ``o = cam_pos`` is the camera optical center in robot base coordinates (meters) and
    ``d`` is the unit ray direction in robot base coordinates.
  - When ``top_left_pad=True`` (default for SmolVLA's top-left ``resize_with_pad`` of 480x640
    frames to 512x512), landscape inputs have top padding of fraction ``1 - 1 / aspect`` (0.25
    for 640x480 -> rows 0..1 of an 8x8 token grid). Tokens whose patch centers fall inside the
    padded region receive zero Plücker rays ``(0, 0, 0, 0, 0, 0)``, while active RGB tokens
    receive exact pinhole rays spanning ``[0, 1]^2``.
"""

from __future__ import annotations

import contextlib
import math

import torch
from torch import Tensor

# SO-101 wrist camera default intrinsics from so101_robot_wristcam.xml (640x480 UVC camera).
SO101_WRIST_CAM_FOVY_DEG: float = 68.0
SO101_WRIST_CAM_ASPECT: float = 640.0 / 480.0

# Exact kinematic chain from src/lerobot/envs/so101_assets/so101_robot_wristcam.xml:
# Each entry is (pos_xyz_m, quat_wxyz) for links base -> shoulder -> upper_arm -> lower_arm -> wrist -> gripper.
# Every arm hinge joint rotates about local axis (0, 0, 1) at the link origin.
_SO101_CHAIN_POS: tuple[tuple[float, float, float], ...] = (
    (0.0388353, -8.97657e-09, 0.0624),  # shoulder (shoulder_pan)
    (-0.0303992, -0.0182778, -0.0542),  # upper_arm (shoulder_lift)
    (-0.11257, -0.028, 1.73763e-16),  # lower_arm (elbow_flex)
    (-0.1349, 0.0052, 3.62355e-17),  # wrist (wrist_flex)
    (5.55112e-17, -0.0611, 0.0181),  # gripper (wrist_roll)
)

_SO101_CHAIN_QUAT_WXYZ: tuple[tuple[float, float, float, float], ...] = (
    (3.56167e-16, 1.22818e-15, -1.0, -4.14635e-16),  # shoulder
    (0.5, -0.5, -0.5, -0.5),  # upper_arm
    (0.707107, -5.98613e-17, -2.58051e-17, 0.707107),  # lower_arm
    (0.707107, 9.58722e-16, -7.51313e-16, -0.707107),  # wrist
    (0.0172091, -0.0172091, 0.706897, 0.706897),  # gripper
)

# <camera name="wrist_cam" pos="-0.002 0.056 -0.038" xyaxes="-1 0 0 0 -0.80 0.60" fovy="68"/>
_SO101_WRIST_CAM_POS: tuple[float, float, float] = (-0.002, 0.056, -0.038)
# Columns are [x_axis, y_axis, z_axis = cross(x_axis, y_axis)]:
# x = (-1, 0, 0), y = (0, -0.80, 0.60), z = (0, 0.60, 0.80)
_SO101_WRIST_CAM_ROT: tuple[tuple[float, float, float], ...] = (
    (-1.0, 0.0, 0.0),
    (0.0, -0.80, 0.60),
    (0.0, 0.60, 0.80),
)


def _quat_wxyz_to_rotmat_tuple(
    q: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], ...]:
    """Convert a (w, x, y, z) quaternion to a normalized 3x3 rotation matrix tuple."""
    w, x, y, z = q
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


_SO101_CHAIN_ROT: tuple[tuple[tuple[float, float, float], ...], ...] = tuple(
    _quat_wxyz_to_rotmat_tuple(q) for q in _SO101_CHAIN_QUAT_WXYZ
)


def compute_so101_wrist_cam_pose(joint_pos_deg: Tensor) -> tuple[Tensor, Tensor]:
    """Compute vectorized analytical FK for the SO-101 ``wrist_cam`` in robot base coordinates.

    Args:
        joint_pos_deg: Joint positions of shape ``[..., >=5]`` where the first 5 entries are
            ``(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll)`` in degrees.

    Returns:
        Tuple ``(cam_pos, cam_rot)`` in float32 (or float64 if input is float64):
          - ``cam_pos``: ``[..., 3]`` camera optical center in meters (base frame).
          - ``cam_rot``: ``[..., 3, 3]`` camera-to-base rotation matrix matching MuJoCo
            ``data.cam_xmat[wrist_cam].reshape(3, 3)`` (columns = ``+X`` right, ``+Y`` up, ``+Z`` back).
    """
    if joint_pos_deg.shape[-1] < 5:
        raise ValueError(
            f"Expected at least 5 arm joints in joint_pos_deg, got shape {tuple(joint_pos_deg.shape)}"
        )

    compute_dtype = torch.float64 if joint_pos_deg.dtype == torch.float64 else torch.float32
    device = joint_pos_deg.device
    lead_shape = joint_pos_deg.shape[:-1]
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, enabled=False)
        if device.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )

    with amp_ctx:
        q_rad = joint_pos_deg[..., :5].to(dtype=compute_dtype) * (math.pi / 180.0)
        cos_q = torch.cos(q_rad)  # [..., 5]
        sin_q = torch.sin(q_rad)  # [..., 5]

        chain_pos = torch.tensor(_SO101_CHAIN_POS, device=device, dtype=compute_dtype)  # [5, 3]
        chain_rot = torch.tensor(_SO101_CHAIN_ROT, device=device, dtype=compute_dtype)  # [5, 3, 3]
        cam_pos_local = torch.tensor(_SO101_WRIST_CAM_POS, device=device, dtype=compute_dtype)  # [3]
        cam_rot_local = torch.tensor(_SO101_WRIST_CAM_ROT, device=device, dtype=compute_dtype)  # [3, 3]

        # Start at base frame: p = 0, R = I
        pos = torch.zeros((*lead_shape, 3), device=device, dtype=compute_dtype)
        rot = torch.eye(3, device=device, dtype=compute_dtype).expand(*lead_shape, 3, 3)

        zero = torch.zeros(lead_shape, device=device, dtype=compute_dtype)
        one = torch.ones(lead_shape, device=device, dtype=compute_dtype)

        for j in range(5):
            # p <- p + R @ p_j
            pos = pos + torch.einsum("...ij,j->...i", rot, chain_pos[j])
            # R_link = R @ R_j
            rot_link = torch.matmul(rot, chain_rot[j])
            # Hinge rotation about local +Z by q_rad[..., j]
            cj = cos_q[..., j]
            sj = sin_q[..., j]
            rz = torch.stack(
                (
                    torch.stack((cj, -sj, zero), dim=-1),
                    torch.stack((sj, cj, zero), dim=-1),
                    torch.stack((zero, zero, one), dim=-1),
                ),
                dim=-2,
            )  # [..., 3, 3]
            rot = torch.matmul(rot_link, rz)

        # Apply rigid gripper -> wrist_cam offset
        cam_pos = pos + torch.einsum("...ij,j->...i", rot, cam_pos_local)
        cam_rot = torch.matmul(rot, cam_rot_local)
        return cam_pos, cam_rot


def compute_plucker_ray_grid(
    joint_pos_deg: Tensor,
    grid_h: int = 8,
    grid_w: int = 8,
    fovy_deg: float = SO101_WRIST_CAM_FOVY_DEG,
    aspect: float = SO101_WRIST_CAM_ASPECT,
    top_left_pad: bool = True,
) -> Tensor:
    """Compute per-patch 6-D Plücker camera rays ``(d, cross(o, d))`` in robot base coordinates.

    Args:
        joint_pos_deg: Joint positions of shape ``[..., >=5]`` in physical degrees.
        grid_h: Visual token grid height (8 for SmolVLA's 64-token 8x8 SigLIP connector output).
        grid_w: Visual token grid width (8 for SmolVLA's 64-token 8x8 SigLIP connector output).
        fovy_deg: Vertical field of view in degrees (68.0 deg for SO-101 ``wrist_cam``).
        aspect: Active RGB image aspect ratio ``width / height`` (``640 / 480`` for SO-101).
        top_left_pad: If True, accounts for SmolVLA's top-left ``resize_with_pad`` to a square
            canvas (rows ``0..1`` on an 8x8 grid are top-padding for 480x640 -> 512x512 and get
            zeroed Plücker rays, while active RGB tokens get exact pinhole rays). If False, the
            ``grid_h x grid_w`` grid maps directly across the full active camera FOV ``[0, 1]^2``.

    Returns:
        Plücker ray tensor of shape ``[..., grid_h * grid_w, 6]`` ordered row-major
        (top-to-bottom, left-to-right), where the first 3 channels are unit ray direction ``d``
        and the last 3 channels are moment ``o x d`` (meters) in the robot base frame.
    """
    device = joint_pos_deg.device
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, enabled=False)
        if device.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with amp_ctx:
        cam_pos, cam_rot = compute_so101_wrist_cam_pose(joint_pos_deg)
        compute_dtype = cam_pos.dtype

        # Patch centers in canvas normalized coordinates [0, 1]
        u_pad = (torch.arange(grid_w, device=device, dtype=compute_dtype) + 0.5) / float(grid_w)
        v_pad = (torch.arange(grid_h, device=device, dtype=compute_dtype) + 0.5) / float(grid_h)
        vv_pad, uu_pad = torch.meshgrid(v_pad, u_pad, indexing="ij")  # [grid_h, grid_w]

        if top_left_pad and aspect != 1.0:
            if aspect > 1.0:
                # Landscape image (e.g. 640x480) padded on the TOP to square canvas (512x512)
                active_h = 1.0 / float(aspect)
                pad_top = 1.0 - active_h
                u_img = uu_pad
                v_img = (vv_pad - pad_top) / active_h
            else:
                # Portrait image padded on the LEFT to square canvas
                active_w = float(aspect)
                pad_left = 1.0 - active_w
                u_img = (uu_pad - pad_left) / active_w
                v_img = vv_pad
            valid_mask = (u_img >= 0.0) & (u_img <= 1.0) & (v_img >= 0.0) & (v_img <= 1.0)
        else:
            u_img = uu_pad
            v_img = vv_pad
            valid_mask = torch.ones_like(u_img, dtype=torch.bool)

        # MuJoCo pinhole camera frame: +X right, +Y up, -Z forward viewing axis
        tan_half_fovy = math.tan(math.radians(float(fovy_deg)) * 0.5)
        tan_half_fovx = tan_half_fovy * float(aspect)
        x_cam = (2.0 * u_img - 1.0) * tan_half_fovx
        y_cam = (1.0 - 2.0 * v_img) * tan_half_fovy
        z_cam = -torch.ones_like(x_cam)

        dirs_cam = torch.stack((x_cam, y_cam, z_cam), dim=-1).reshape(grid_h * grid_w, 3)  # [N, 3]
        dirs_cam = dirs_cam / torch.linalg.norm(dirs_cam, dim=-1, keepdim=True).clamp_min(1e-8)

        # Transform ray directions into base frame: d_world = R_cam @ d_cam
        dirs_world = torch.einsum("...ij,nj->...ni", cam_rot, dirs_cam)  # [..., N, 3]
        origin_exp = cam_pos.unsqueeze(-2).expand_as(dirs_world)  # [..., N, 3]
        moment = torch.linalg.cross(origin_exp, dirs_world, dim=-1)  # [..., N, 3]

        plucker = torch.cat((dirs_world, moment), dim=-1)  # [..., N, 6]
        if top_left_pad and aspect != 1.0:
            valid_flat = valid_mask.reshape(grid_h * grid_w, 1)
            plucker = torch.where(valid_flat, plucker, torch.zeros_like(plucker))
        return plucker
