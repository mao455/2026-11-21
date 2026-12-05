from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np


FILE_PATH = Path(__file__).resolve()
DIR_PATH = FILE_PATH.parent.parent
ROBOT_ASSET_DIR = DIR_PATH / "assets" / "xarm7_leap_right"
DEFAULT_HAND_URDF = ROBOT_ASSET_DIR / "xarm7_leap_right_new.urdf"
DEFAULT_FIXED_HAND_URDF = ROBOT_ASSET_DIR / "leap_hand_fixed.urdf"
DEFAULT_HOLDER_MESH = ROBOT_ASSET_DIR / "leap_hand_meshes" / "visual" / "holder_convex_adjust.STL"
DEFAULT_HAND_ROOT_LINK = "palm_lower"
REPLAY_ROBOT_ROOT_POSE_ENV = (0.0, 0.0, 0.005, 1.0, 0.0, 0.0, 0.0)
# Isaac/PhysX stores current_all_joint_values in env.hand.joint_names order.
# The recorded pkl does not include names, and this order is not the same as
# the URDF XML order.
SOURCE_LEAP_JOINT_NAMES = [
    "leap_1", "leap_12", "leap_5", "leap_9",
    "leap_0", "leap_13", "leap_4", "leap_8",
    "leap_2", "leap_14", "leap_6", "leap_10",
    "leap_3", "leap_15", "leap_7", "leap_11",
]
SOURCE_FULL_JOINT_NAMES = [f"joint{i}" for i in range(1, 8)] + SOURCE_LEAP_JOINT_NAMES
REPLAY_CONTROL_JOINT_NAMES = ["leap_0", "leap_1", "leap_2", "leap_3", "leap_12", "leap_13", "leap_14", "leap_15"]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    cwd_path = path.resolve()
    if cwd_path.exists():
        return cwd_path
    return (DIR_PATH / path).resolve()


def _sanitize_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return clean or "object"


parser = argparse.ArgumentParser(
    description=(
        "Generate synthesized pinch-grasp candidates from URDF FK only. "
        "Hand holder poses are computed from a URDF and seed joint configuration; "
        "object pose is optimized with sx/sy/sz, full SO(3), xyz translation, and triangle barycentric contacts."
    )
)
parser.add_argument("--obj_path", required=True, help="Object mesh path. OBJ/STL/USD are supported by trimesh.")
parser.add_argument("--hand_urdf", default=str(DEFAULT_HAND_URDF), help="Hand or full robot URDF used for FK.")
parser.add_argument("--fixed_hand_urdf", default=str(DEFAULT_FIXED_HAND_URDF), help="Hand-only URDF used by downstream visualization/planning.")
parser.add_argument("--hand_root_link", default=DEFAULT_HAND_ROOT_LINK, help="Full-robot link used as fixed-hand root pose.")
parser.add_argument("--output_dir", default=str(DIR_PATH / "outputs" / "synth_grasp"))
parser.add_argument("--seed_pkl", default=str(DIR_PATH / "grasp_small_obj" / "recording_1.pkl"))
parser.add_argument("--seed_frame", type=int, default=-1)
parser.add_argument(
    "--robot_root_pose_env",
    type=float,
    nargs=7,
    default=REPLAY_ROBOT_ROOT_POSE_ENV,
    metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
    help="Robot root pose in env/world coordinates. Default matches replay.py task init_state pos=(0,0,0.005).",
)
parser.add_argument(
    "--seed_joint_order",
    choices=("source_full", "urdf", "auto"),
    default="source_full",
    help="How to interpret seed arrays when the pkl has no joint_names.",
)
parser.add_argument("--sample_idx", type=int, default=0)
parser.add_argument("--num_samples", type=int, default=1)
parser.add_argument(
    "--object_pose_env",
    type=float,
    nargs=7,
    default=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
    help="Initial object pose. Optimization applies a full 6DoF object pose update around this initial pose.",
)
parser.add_argument("--placement_clearance", type=float, default=0.0)
parser.add_argument("--min_hand_z_lift", "--min_hand_root_z_lift", dest="min_hand_z_lift", type=float, default=0.0)
parser.add_argument("--max_hand_z_lift", "--max_hand_root_z_lift", dest="max_hand_z_lift", type=float, default=0.10)
parser.add_argument(
    "--holder_object_bottom_margin",
    type=float,
    default=0.002,
    help="Relative constraint margin: min whole-hand z must be at least this much above min object z.",
)
parser.add_argument("--holder_object_bottom_weight", type=float, default=10000.0)
parser.add_argument("--min_scale", type=float, default=0.05)
parser.add_argument("--max_scale", type=float, default=10.0)
parser.add_argument("--surface_contact_tolerance", type=float, default=0.003)
parser.add_argument("--min_normal_alignment", type=float, default=0.35)
parser.add_argument("--opposite_normal_min", type=float, default=0.85)
parser.add_argument("--object_pair_samples", type=int, default=4096)
parser.add_argument("--antipodal_rank_pool", type=int, default=128)
parser.add_argument("--hand_surface_samples", type=int, default=4096)
parser.add_argument("--hand_pair_rank_pool", type=int, default=256)
parser.add_argument("--hand_triangle_pool", type=int, default=256, help="Metadata only; triangle pool is generated offline in --hand_triangle_pair_pkl.")
parser.add_argument("--hand_triangle_pair_limit", type=int, default=0, help="Number of cached holder triangle pairs to use. <=0 uses all pairs in the cache record.")
parser.add_argument(
    "--hand_triangle_pair_pkl",
    default=str(DIR_PATH / "outputs" / "holder_triangle_pairs" / "seed_holder_triangle_pairs_pool256.pkl"),
    help="Optional offline holder triangle pair cache. Synthesis reads face ids from this file and recomputes FK coordinates.",
)
parser.add_argument(
    "--object_collision_manifest",
    default="",
    help="Optional CoACD collision_manifest.json. Synthesis still optimizes on --obj_path, but saves matching collision mesh paths.",
)
parser.add_argument("--max_candidate_tasks", type=int, default=4096)
parser.add_argument("--optimization_batch_size", type=int, default=1000)
parser.add_argument("--candidate_limit", type=int, default=0)
parser.add_argument(
    "--save_infeasible_candidates",
    action="store_true",
    default=False,
    help="Debug only: save rejected candidates when no feasible candidate exists.",
)
parser.add_argument("--surface_seed", type=int, default=0)
parser.add_argument("--surface_seed_stride", type=int, default=9973)
parser.add_argument("--opt_steps", type=int, default=100)
parser.add_argument("--opt_lr", type=float, default=0.05)
parser.add_argument("--opt_restarts", type=int, default=1)
parser.add_argument("--contact_weight", type=float, default=1.0)
parser.add_argument("--normal_weight", type=float, default=0.001)
parser.add_argument("--scale_regularization_weight", type=float, default=0.001)
parser.add_argument("--anisotropy_weight", type=float, default=0.0005)
parser.add_argument("--progress_interval", type=int, default=250)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--headless", action="store_true", default=False, help="Accepted for compatibility; ignored.")
args_cli = parser.parse_args()

OBJ_PATH = _resolve_path(args_cli.obj_path)
HAND_URDF = _resolve_path(args_cli.hand_urdf)
FIXED_HAND_URDF = _resolve_path(args_cli.fixed_hand_urdf)
SEED_PKL = _resolve_path(args_cli.seed_pkl) if str(args_cli.seed_pkl).strip() else None
HAND_TRIANGLE_PAIR_PKL = _resolve_path(args_cli.hand_triangle_pair_pkl) if str(args_cli.hand_triangle_pair_pkl).strip() else None
OBJECT_COLLISION_MANIFEST = _resolve_path(args_cli.object_collision_manifest) if str(args_cli.object_collision_manifest).strip() else None
if not OBJ_PATH.exists():
    parser.error(f"Object mesh not found: {OBJ_PATH}")
if not HAND_URDF.exists():
    parser.error(f"Hand URDF not found: {HAND_URDF}")
if not FIXED_HAND_URDF.exists():
    parser.error(f"Fixed hand URDF not found: {FIXED_HAND_URDF}")
if SEED_PKL is not None and not SEED_PKL.exists():
    parser.error(f"Seed pkl not found: {SEED_PKL}")
if HAND_TRIANGLE_PAIR_PKL is not None and not HAND_TRIANGLE_PAIR_PKL.exists():
    parser.error(f"Hand triangle pair cache not found: {HAND_TRIANGLE_PAIR_PKL}")
if OBJECT_COLLISION_MANIFEST is not None and not OBJECT_COLLISION_MANIFEST.exists():
    parser.error(f"Object collision manifest not found: {OBJECT_COLLISION_MANIFEST}")

import torch
import trimesh


@dataclass
class MeshData:
    vertices: np.ndarray
    triangles: np.ndarray
    face_normals: np.ndarray
    face_areas: np.ndarray
    bounds_min: np.ndarray
    bounds_max: np.ndarray


@dataclass
class Joint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray


@dataclass
class LinkMesh:
    mesh_path: Path
    origin: np.ndarray
    scale: np.ndarray


@dataclass
class RobotModel:
    movable_joints: list[str]
    children: dict[str, list[Joint]]
    root_link: str
    link_meshes: dict[str, list[LinkMesh]]


@dataclass
class HolderSamples:
    points_w: np.ndarray
    normals_w: np.ndarray
    points_local: np.ndarray
    normals_local: np.ndarray
    link_name: str
    surface_link_name: str


@dataclass
class HolderTriangles:
    triangles_w: np.ndarray
    normals_w: np.ndarray
    triangles_local: np.ndarray
    normals_local: np.ndarray
    face_ids: np.ndarray
    link_name: str
    surface_link_name: str


@dataclass
class HandPair:
    rank: int
    points_w: np.ndarray
    normals_w: np.ndarray
    points_local: np.ndarray
    normals_local: np.ndarray
    holder_centers_w: np.ndarray
    holder_axis_w: np.ndarray
    holder_min_z_w: float
    whole_hand_min_z_w: float
    link_names: list[str]
    surface_link_names: list[str]
    surface_indices: np.ndarray
    score: float
    alignment: float
    triangles_w: np.ndarray | None = None
    triangles_local: np.ndarray | None = None
    hand_barycentric_init: np.ndarray | None = None


@dataclass
class FacePair:
    rank: int
    face_ids: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    score: float
    opposite_normal: float


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def parse_vec(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(x) for x in text.split()], dtype=np.float64)


def translation_matrix(xyz: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return out


def rpy_matrix(rpy: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64).reshape(3)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def origin_matrix(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    out = translation_matrix(xyz)
    out[:3, :3] = rpy_matrix(rpy)
    return out


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    axis = axis / max(np.linalg.norm(axis), 1.0e-12)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    c1 = 1.0 - c
    rot = np.array(
        [
            [c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1],
        ],
        dtype=np.float64,
    )
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    return out


def quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    quat = quat / max(np.linalg.norm(quat), 1.0e-12)
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_wxyz_to_matrix(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64).reshape(7)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = quat_wxyz_to_matrix(pose[3:7])
    out[:3, 3] = pose[:3]
    return out


def quat_wxyz_from_matrix(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        quat = np.array(
            [0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s],
            dtype=np.float64,
        )
    else:
        idx = int(np.argmax(np.diag(rot)))
        if idx == 0:
            s = math.sqrt(max(1 + rot[0, 0] - rot[1, 1] - rot[2, 2], 1.0e-12)) * 2
            quat = np.array([(rot[2, 1] - rot[1, 2]) / s, 0.25 * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s])
        elif idx == 1:
            s = math.sqrt(max(1 + rot[1, 1] - rot[0, 0] - rot[2, 2], 1.0e-12)) * 2
            quat = np.array([(rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s, 0.25 * s, (rot[1, 2] + rot[2, 1]) / s])
        else:
            s = math.sqrt(max(1 + rot[2, 2] - rot[0, 0] - rot[1, 1], 1.0e-12)) * 2
            quat = np.array([(rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, 0.25 * s])
    return quat / max(np.linalg.norm(quat), 1.0e-12)


def pose_wxyz_from_matrix(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    return np.concatenate([transform[:3, 3], quat_wxyz_from_matrix(transform[:3, :3])])


def yaw_matrix_torch(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([torch.stack([c, -s, z]), torch.stack([s, c, z]), torch.stack([z, z, o])])


def yaw_matrix_torch_batch(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    row0 = torch.stack([c, -s, z], dim=-1)
    row1 = torch.stack([s, c, z], dim=-1)
    row2 = torch.stack([z, z, o], dim=-1)
    return torch.stack([row0, row1, row2], dim=1)


def so3_exp_map_torch_batch(rotvec: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.vector_norm(rotvec, dim=1).clamp_min(1.0e-12)
    axis = rotvec / theta[:, None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)
    k = torch.stack(
        [
            torch.stack([zeros, -z, y], dim=1),
            torch.stack([z, zeros, -x], dim=1),
            torch.stack([-y, x, zeros], dim=1),
        ],
        dim=1,
    )
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).view(1, 3, 3)
    sin_t = torch.sin(theta).view(-1, 1, 1)
    cos_t = torch.cos(theta).view(-1, 1, 1)
    return eye + sin_t * k + (1.0 - cos_t) * torch.bmm(k, k)


def matrix_yaw_np(rot: np.ndarray) -> float:
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    return float(math.atan2(rot[1, 0], rot[0, 0]))


def so3_exp_map_np(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rotvec))
    if theta <= 1.0e-12:
        return np.eye(3, dtype=np.float64)
    axis = rotvec / theta
    x, y, z = axis
    k = np.asarray(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def rotation_vector_between_np(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src = np.asarray(src, dtype=np.float64).reshape(3)
    dst = np.asarray(dst, dtype=np.float64).reshape(3)
    src_norm = float(np.linalg.norm(src))
    dst_norm = float(np.linalg.norm(dst))
    if src_norm <= 1.0e-12 or dst_norm <= 1.0e-12:
        return np.zeros(3, dtype=np.float64)
    a = src / src_norm
    b = dst / dst_norm
    cross = np.cross(a, b)
    cross_norm = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if cross_norm <= 1.0e-12:
        if dot > 0.0:
            return np.zeros(3, dtype=np.float64)
        basis = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(a)))]
        axis = np.cross(a, basis)
        axis = axis / max(float(np.linalg.norm(axis)), 1.0e-12)
        return axis * math.pi
    axis = cross / cross_norm
    angle = math.atan2(cross_norm, dot)
    return axis * angle


def rotation_matrix_to_rotvec_np(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    cos_angle = float(np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cos_angle)
    if angle <= 1.0e-12:
        return np.zeros(3, dtype=np.float64)
    if abs(math.pi - angle) <= 1.0e-5:
        axis = np.asarray(
            [
                math.sqrt(max((rot[0, 0] + 1.0) * 0.5, 0.0)),
                math.sqrt(max((rot[1, 1] + 1.0) * 0.5, 0.0)),
                math.sqrt(max((rot[2, 2] + 1.0) * 0.5, 0.0)),
            ],
            dtype=np.float64,
        )
        axis[0] = math.copysign(axis[0], rot[2, 1] - rot[1, 2])
        axis[1] = math.copysign(axis[1], rot[0, 2] - rot[2, 0])
        axis[2] = math.copysign(axis[2], rot[1, 0] - rot[0, 1])
        axis = axis / max(float(np.linalg.norm(axis)), 1.0e-12)
        return axis * angle
    axis = np.asarray(
        [
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * math.sin(angle))
    return axis * angle


def normalize_torch(v: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(eps)


def orthonormal_frame_torch(axis: torch.Tensor, normal_hint: torch.Tensor) -> torch.Tensor:
    x = normalize_torch(axis)
    y = normal_hint - torch.sum(normal_hint * x, dim=1, keepdim=True) * x
    y_norm = torch.linalg.vector_norm(y, dim=1, keepdim=True)
    basis = torch.eye(3, device=axis.device, dtype=axis.dtype)
    fallback = basis[torch.argmin(torch.abs(x), dim=1)]
    fallback_y = fallback - torch.sum(fallback * x, dim=1, keepdim=True) * x
    y = torch.where(y_norm > 1.0e-6, y, fallback_y)
    y = normalize_torch(y)
    z = normalize_torch(torch.cross(x, y, dim=1))
    y = normalize_torch(torch.cross(z, x, dim=1))
    return torch.stack([x, y, z], dim=2)


def procrustes_rotation_with_antipodal_normals_torch(
    src_points: torch.Tensor,
    dst_points: torch.Tensor,
    src_normals: torch.Tensor,
    hand_normals: torch.Tensor,
    normal_weight: float,
) -> torch.Tensor:
    src_points = torch.nan_to_num(src_points, nan=0.0, posinf=0.0, neginf=0.0)
    dst_points = torch.nan_to_num(dst_points, nan=0.0, posinf=0.0, neginf=0.0)
    src_normals = normalize_torch(torch.nan_to_num(src_normals, nan=0.0, posinf=0.0, neginf=0.0))
    hand_normals = normalize_torch(torch.nan_to_num(hand_normals, nan=0.0, posinf=0.0, neginf=0.0))
    src_centered = src_points - torch.mean(src_points, dim=1, keepdim=True)
    dst_centered = dst_points - torch.mean(dst_points, dim=1, keepdim=True)
    covariance = torch.bmm(dst_centered.transpose(1, 2), src_centered)
    if float(normal_weight) != 0.0:
        target_normals = -hand_normals
        covariance = covariance + float(normal_weight) * torch.bmm(
            target_normals.transpose(1, 2),
            src_normals,
        )
    covariance = torch.nan_to_num(covariance, nan=0.0, posinf=0.0, neginf=0.0)
    u, _, vh = torch.linalg.svd(covariance)
    rot = torch.bmm(u, vh)
    det = torch.linalg.det(rot)
    correction = torch.ones((rot.shape[0], 3), device=rot.device, dtype=rot.dtype)
    correction[:, 2] = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
    rot = torch.bmm(torch.bmm(u, torch.diag_embed(correction)), vh)
    return rot


def parse_robot_model(urdf_path: Path) -> RobotModel:
    root = ET.parse(str(urdf_path)).getroot()
    joints: list[Joint] = []
    children: dict[str, list[Joint]] = {}
    child_links = set()
    parent_links = set()
    link_meshes: dict[str, list[LinkMesh]] = {}
    for link in root.findall("link"):
        link_name = str(link.attrib["name"])
        for tag in ("collision", "visual"):
            elem = link.find(tag)
            if elem is None:
                continue
            mesh_elem = elem.find("geometry/mesh")
            if mesh_elem is None or "filename" not in mesh_elem.attrib:
                continue
            origin = elem.find("origin")
            xyz = parse_vec(None if origin is None else origin.attrib.get("xyz"), (0, 0, 0))
            rpy = parse_vec(None if origin is None else origin.attrib.get("rpy"), (0, 0, 0))
            filename = str(mesh_elem.attrib["filename"])
            mesh_path = Path(filename)
            if not mesh_path.is_absolute():
                mesh_path = (urdf_path.parent / mesh_path).resolve()
            scale = parse_vec(mesh_elem.attrib.get("scale"), (1, 1, 1))
            link_meshes.setdefault(link_name, []).append(
                LinkMesh(mesh_path=mesh_path, origin=origin_matrix(xyz, rpy), scale=scale)
            )
    for elem in root.findall("joint"):
        name = str(elem.attrib["name"])
        joint_type = str(elem.attrib.get("type", "fixed"))
        parent = elem.find("parent").attrib["link"]
        child = elem.find("child").attrib["link"]
        origin = elem.find("origin")
        xyz = parse_vec(None if origin is None else origin.attrib.get("xyz"), (0, 0, 0))
        rpy = parse_vec(None if origin is None else origin.attrib.get("rpy"), (0, 0, 0))
        axis = parse_vec(None if elem.find("axis") is None else elem.find("axis").attrib.get("xyz"), (1, 0, 0))
        joint = Joint(name=name, joint_type=joint_type, parent=parent, child=child, origin=origin_matrix(xyz, rpy), axis=axis)
        joints.append(joint)
        children.setdefault(parent, []).append(joint)
        parent_links.add(parent)
        child_links.add(child)
    roots = sorted(parent_links - child_links)
    root_link = roots[0] if roots else (joints[0].parent if joints else "world")
    return RobotModel(
        movable_joints=[j.name for j in joints if j.joint_type != "fixed"],
        children=children,
        root_link=root_link,
        link_meshes=link_meshes,
    )


def joint_motion(joint: Joint, q: float) -> np.ndarray:
    if joint.joint_type in ("revolute", "continuous"):
        return axis_angle_matrix(joint.axis, q)
    if joint.joint_type == "prismatic":
        axis = joint.axis / max(np.linalg.norm(joint.axis), 1.0e-12)
        return translation_matrix(axis * q)
    return np.eye(4, dtype=np.float64)


def forward_kinematics(model: RobotModel, q_map: dict[str, float], root_pose: np.ndarray) -> dict[str, np.ndarray]:
    transforms = {model.root_link: pose_wxyz_to_matrix(root_pose)}
    stack = [model.root_link]
    while stack:
        parent = stack.pop()
        for joint in model.children.get(parent, []):
            transforms[joint.child] = transforms[parent] @ joint.origin @ joint_motion(joint, q_map.get(joint.name, 0.0))
            stack.append(joint.child)
    return transforms


def load_seed_q(model: RobotModel, seed_pkl: Path | None, seed_frame: int) -> tuple[dict[str, float], np.ndarray, list[str], np.ndarray]:
    q_map = {name: 0.0 for name in model.movable_joints}
    q_values = np.zeros(len(model.movable_joints), dtype=np.float32)
    seed_names = list(model.movable_joints)
    target_action = np.zeros(len(REPLAY_CONTROL_JOINT_NAMES), dtype=np.float32)
    if seed_pkl is None:
        return q_map, q_values.reshape(1, -1), seed_names, target_action
    with seed_pkl.open("rb") as f:
        data = pickle.load(f)
    if "current_all_joint_values" in data:
        arr = np.asarray(data["current_all_joint_values"])
        frame = seed_frame if seed_frame >= 0 else arr.shape[0] + seed_frame
        raw = np.asarray(arr[frame], dtype=np.float32).reshape(-1)
    elif "current_joint_values" in data:
        arr = np.asarray(data["current_joint_values"])
        frame = seed_frame if seed_frame >= 0 else arr.shape[0] + seed_frame
        raw = np.asarray(arr[frame], dtype=np.float32).reshape(-1)
    else:
        raise KeyError(f"{seed_pkl} has no current_all_joint_values/current_joint_values")
    explicit_names = data.get("joint_names") or data.get("control_joint_names")
    if explicit_names and len(explicit_names) == raw.size:
        seed_names = [str(x) for x in explicit_names]
    elif args_cli.seed_joint_order == "source_full" and raw.size == len(SOURCE_FULL_JOINT_NAMES):
        seed_names = list(SOURCE_FULL_JOINT_NAMES)
    elif raw.size == len(model.movable_joints):
        seed_names = list(model.movable_joints)
    elif args_cli.seed_joint_order == "auto" and raw.size == len(SOURCE_FULL_JOINT_NAMES):
        seed_names = list(SOURCE_FULL_JOINT_NAMES)
    else:
        raise ValueError(
            f"Cannot map seed dim {raw.size} to URDF movable joints {len(model.movable_joints)}. "
            "Pass --seed_joint_order urdf/source_full or use a seed with joint_names."
        )
    for name, value in zip(seed_names, raw, strict=False):
        if name in q_map:
            q_map[name] = float(value)
    q_values = np.asarray([q_map.get(name, 0.0) for name in model.movable_joints], dtype=np.float32).reshape(1, -1)
    if "target_action" in data:
        arr = np.asarray(data["target_action"])
        frame = seed_frame if seed_frame >= 0 else arr.shape[0] + seed_frame
        target_action = np.asarray(arr[frame], dtype=np.float32).reshape(-1)
    else:
        target_action = np.asarray([q_map.get(name, 0.0) for name in REPLAY_CONTROL_JOINT_NAMES], dtype=np.float32)
    return q_map, q_values, list(model.movable_joints), target_action


def load_trimesh_any(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene" if path.suffix.lower() in {".usd", ".usda", ".usdc"} else "mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = []
        for geom_name, geom in loaded.geometry.items():
            transform, _ = loaded.graph.get(geom_name)
            mesh = geom.copy()
            mesh.apply_transform(transform)
            meshes.append(mesh)
        if not meshes:
            raise ValueError(f"No mesh geometry found in {path}")
        loaded = trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh) or loaded.vertices.size == 0 or loaded.faces.size == 0:
        raise ValueError(f"Could not load valid mesh: {path}")
    return loaded


def mesh_data_from_trimesh(mesh: trimesh.Trimesh) -> MeshData:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = double_area > 1.0e-12
    faces = faces[valid]
    triangles = triangles[valid]
    cross = cross[valid]
    double_area = double_area[valid]
    return MeshData(
        vertices=vertices,
        triangles=triangles,
        face_normals=cross / double_area[:, None],
        face_areas=0.5 * double_area,
        bounds_min=vertices.min(axis=0),
        bounds_max=vertices.max(axis=0),
    )


def load_mesh_data(path: Path) -> MeshData:
    return mesh_data_from_trimesh(load_trimesh_any(path))


def _load_object_collision_info(manifest_path: Path | None, obj_path: Path) -> dict:
    if manifest_path is None:
        return {}
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    objects = manifest.get("objects", {})
    obj_resolved = obj_path.resolve()
    record = objects.get(str(obj_resolved)) or objects.get(str(obj_path))
    if record is None:
        for item in objects.values():
            if not isinstance(item, dict):
                continue
            source = item.get("source_mesh")
            try:
                if source and Path(source).expanduser().resolve() == obj_resolved:
                    record = item
                    break
            except Exception:
                pass
            if item.get("source_relative_path") == obj_path.name or Path(str(item.get("source_relative_path", ""))).name == obj_path.name:
                record = item
                break
    if record is None:
        print(f"[WARN] no CoACD collision manifest entry for object: {obj_path}", flush=True)
        return {
            "object_collision_manifest": str(manifest_path),
            "object_collision_available": False,
        }
    return {
        "object_collision_available": True,
        "object_collision_manifest": str(manifest_path),
        "object_visual_mesh_path": str(obj_path),
        "object_collision_method": str(record.get("method", manifest.get("mode", "coacd"))),
        "object_collision_mesh_path": str(record.get("decomposed_obj", "")),
        "object_collision_urdf": str(record.get("coacd_urdf", "")),
        "object_collision_parts": [str(p) for p in record.get("collision_parts", [])],
        "object_collision_num_parts": int(record.get("num_collision_parts", len(record.get("collision_parts", [])))),
        "object_collision_approximation": "convexDecomposition",
    }


def _load_object_support_vertices(mesh: MeshData, object_collision_info: dict) -> tuple[np.ndarray, dict]:
    collision_mesh_path = str(object_collision_info.get("object_collision_mesh_path", "")).strip()
    if collision_mesh_path:
        path = Path(collision_mesh_path).expanduser()
        if not path.is_absolute():
            path = _resolve_path(path)
        if path.exists():
            try:
                collision_mesh = load_trimesh_any(path)
                vertices = np.asarray(collision_mesh.vertices, dtype=np.float64)
                if vertices.size > 0:
                    return vertices, {
                        "object_support_vertex_source": "coacd_decomposed_collision_mesh",
                        "object_support_vertex_mesh_path": str(path),
                        "object_support_vertex_count": int(vertices.shape[0]),
                    }
            except Exception as exc:
                print(f"[WARN] failed to load CoACD support vertices from {path}: {exc}", flush=True)

    return np.asarray(mesh.vertices, dtype=np.float64), {
        "object_support_vertex_source": "visual_mesh_fallback",
        "object_support_vertex_mesh_path": "",
        "object_support_vertex_count": int(mesh.vertices.shape[0]),
    }


def sample_mesh_surface(mesh: MeshData, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = mesh.face_areas / max(float(np.sum(mesh.face_areas)), 1.0e-12)
    face_ids = rng.choice(len(mesh.face_areas), size=max(1, int(count)), replace=True, p=probs)
    tris = mesh.triangles[face_ids]
    u = rng.random(len(face_ids))
    v = rng.random(len(face_ids))
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    w = 1.0 - u - v
    points = w[:, None] * tris[:, 0] + u[:, None] * tris[:, 1] + v[:, None] * tris[:, 2]
    return points, mesh.face_normals[face_ids], face_ids.astype(np.int64)


def holder_mesh_for_link(model: RobotModel, link_name: str) -> LinkMesh:
    meshes = model.link_meshes.get(link_name, [])
    for item in meshes:
        if item.mesh_path.name == DEFAULT_HOLDER_MESH.name:
            return item
    for item in meshes:
        if item.mesh_path.suffix.lower() in {".stl", ".obj"}:
            return item
    raise RuntimeError(f"No holder mesh found for link {link_name} in {HAND_URDF}")


def sample_holder_link(model: RobotModel, fk: dict[str, np.ndarray], link_name: str, surface_link_name: str, count: int, seed: int) -> HolderSamples:
    mesh_info = holder_mesh_for_link(model, link_name)
    mesh = load_trimesh_any(mesh_info.mesh_path)
    mesh.apply_scale(mesh_info.scale)
    mesh_data = mesh_data_from_trimesh(mesh)
    points, normals, _ = sample_mesh_surface(mesh_data, count, np.random.default_rng(seed))
    local_points = (mesh_info.origin[:3, :3] @ points.T).T + mesh_info.origin[:3, 3]
    local_normals = (mesh_info.origin[:3, :3] @ normals.T).T
    local_normals = local_normals / np.linalg.norm(local_normals, axis=1, keepdims=True).clip(1.0e-12)
    link_tf = fk[link_name]
    world_points = (link_tf[:3, :3] @ local_points.T).T + link_tf[:3, 3]
    world_normals = (link_tf[:3, :3] @ local_normals.T).T
    world_normals = world_normals / np.linalg.norm(world_normals, axis=1, keepdims=True).clip(1.0e-12)
    return HolderSamples(
        points_w=world_points,
        normals_w=world_normals,
        points_local=local_points,
        normals_local=local_normals,
        link_name=link_name,
        surface_link_name=surface_link_name,
    )


def holder_triangles_for_link(model: RobotModel, fk: dict[str, np.ndarray], link_name: str, surface_link_name: str) -> HolderTriangles:
    mesh_info = holder_mesh_for_link(model, link_name)
    mesh = load_trimesh_any(mesh_info.mesh_path)
    mesh.apply_scale(mesh_info.scale)
    mesh_data = mesh_data_from_trimesh(mesh)
    local_triangles = (mesh_info.origin[:3, :3] @ mesh_data.triangles.reshape(-1, 3).T).T.reshape(-1, 3, 3)
    local_triangles = local_triangles + mesh_info.origin[:3, 3].reshape(1, 1, 3)
    local_normals = (mesh_info.origin[:3, :3] @ mesh_data.face_normals.T).T
    local_normals = local_normals / np.linalg.norm(local_normals, axis=1, keepdims=True).clip(1.0e-12)
    link_tf = fk[link_name]
    world_triangles = (link_tf[:3, :3] @ local_triangles.reshape(-1, 3).T).T.reshape(-1, 3, 3)
    world_triangles = world_triangles + link_tf[:3, 3].reshape(1, 1, 3)
    world_normals = (link_tf[:3, :3] @ local_normals.T).T
    world_normals = world_normals / np.linalg.norm(world_normals, axis=1, keepdims=True).clip(1.0e-12)
    return HolderTriangles(
        triangles_w=world_triangles,
        normals_w=world_normals,
        triangles_local=local_triangles,
        normals_local=local_normals,
        face_ids=np.arange(world_triangles.shape[0], dtype=np.int64),
        link_name=link_name,
        surface_link_name=surface_link_name,
    )


def whole_hand_vertex_min_z(model: RobotModel, fk: dict[str, np.ndarray]) -> float:
    min_z = float("inf")
    found = False
    for link_name, meshes in model.link_meshes.items():
        if link_name not in fk:
            continue
        for mesh_info in meshes:
            if not mesh_info.mesh_path.exists():
                continue
            mesh = load_trimesh_any(mesh_info.mesh_path)
            mesh.apply_scale(mesh_info.scale)
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            if vertices.size == 0:
                continue
            local_points = (mesh_info.origin[:3, :3] @ vertices.T).T + mesh_info.origin[:3, 3]
            link_tf = fk[link_name]
            world_points = (link_tf[:3, :3] @ local_points.T).T + link_tf[:3, 3]
            min_z = min(min_z, float(np.min(world_points[:, 2])))
            found = True
    if not found:
        raise RuntimeError(f"No hand meshes found for whole-hand table clearance in {HAND_URDF}")
    return min_z


def prepare_holder_samples(model: RobotModel, fk: dict[str, np.ndarray], count: int, seed: int) -> tuple[HolderSamples, HolderSamples]:
    index_link = "fingertip_holder"
    thumb_link = "thumb_holder" if "thumb_holder" in fk else "thumb_fingertip"
    return (
        sample_holder_link(model, fk, index_link, "fingertip_holder", count, seed),
        sample_holder_link(model, fk, thumb_link, "thumb_holder", count, seed + 7919),
    )


def prepare_holder_triangles(model: RobotModel, fk: dict[str, np.ndarray]) -> tuple[HolderTriangles, HolderTriangles]:
    index_link = "fingertip_holder"
    thumb_link = "thumb_holder" if "thumb_holder" in fk else "thumb_fingertip"
    return (
        holder_triangles_for_link(model, fk, index_link, "fingertip_holder"),
        holder_triangles_for_link(model, fk, thumb_link, "thumb_holder"),
    )


def inner_holder_point_count(pair_count: int, sample_count: int) -> int:
    pair_count = max(1, int(pair_count))
    sample_count = max(1, int(sample_count))
    # Keep a dense patch on each holder: K grows with requested pair count,
    # while remaining bounded by the number of sampled surface points.
    target = max(32, int(math.ceil(math.sqrt(pair_count) * 16.0)))
    return min(sample_count, target)


def select_inner_holder_region(index: HolderSamples, thumb: HolderSamples, pair_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = thumb.points_w.mean(axis=0) - index.points_w.mean(axis=0)
    axis = axis / max(np.linalg.norm(axis), 1.0e-12)
    index_proj = index.points_w @ axis
    thumb_proj = thumb.points_w @ axis
    index_k = inner_holder_point_count(pair_count, index_proj.size)
    thumb_k = inner_holder_point_count(pair_count, thumb_proj.size)
    index_ids = np.argsort(index_proj)[-index_k:]
    thumb_ids = np.argsort(thumb_proj)[:thumb_k]
    if index_ids.size == 0 or thumb_ids.size == 0:
        raise RuntimeError(f"Holder inner sample set is empty: index={index_ids.size}, thumb={thumb_ids.size}")
    return index_ids.astype(np.int64), thumb_ids.astype(np.int64), axis


def sample_hand_pairs(index: HolderSamples, thumb: HolderSamples, whole_hand_min_z: float, seed: int, count: int) -> list[HandPair]:
    rng = np.random.default_rng(seed)
    index_ids, thumb_ids, pinch_axis = select_inner_holder_region(index, thumb, int(count))
    holder_centers = np.stack([index.points_w.mean(axis=0), thumb.points_w.mean(axis=0)]).astype(np.float64)
    holder_min_z = float(min(np.min(index.points_w[:, 2]), np.min(thumb.points_w[:, 2])))
    pair_grid_size = int(index_ids.size * thumb_ids.size)
    raw_count = max(int(count) * 16, int(count), 1)
    if pair_grid_size <= raw_count:
        idx, th = np.meshgrid(index_ids, thumb_ids, indexing="ij")
        idx = idx.reshape(-1)
        th = th.reshape(-1)
    else:
        idx = rng.choice(index_ids, size=raw_count, replace=True)
        th = rng.choice(thumb_ids, size=raw_count, replace=True)
    deltas = thumb.points_w[th] - index.points_w[idx]
    widths = np.linalg.norm(deltas, axis=1)
    valid = widths > 1.0e-8
    axes = np.zeros_like(deltas)
    axes[valid] = deltas[valid] / widths[valid, None]
    pair_alignment = np.abs(axes @ pinch_axis)
    normal_opposition = -(index.normals_w[idx] * thumb.normals_w[th]).sum(axis=1)
    score = (1.0 - pair_alignment) + 0.25 * np.maximum(0.0, 0.2 - normal_opposition)
    score[~valid] = np.inf
    order = np.argsort(score)[: max(1, int(count))]
    pairs = []
    for rank, item in enumerate(order):
        i, j = int(idx[item]), int(th[item])
        pairs.append(
            HandPair(
                rank=rank,
                points_w=np.stack([index.points_w[i], thumb.points_w[j]]),
                normals_w=np.stack([index.normals_w[i], thumb.normals_w[j]]),
                points_local=np.stack([index.points_local[i], thumb.points_local[j]]),
                normals_local=np.stack([index.normals_local[i], thumb.normals_local[j]]),
                holder_centers_w=holder_centers,
                holder_axis_w=pinch_axis.astype(np.float64),
                holder_min_z_w=holder_min_z,
                whole_hand_min_z_w=float(whole_hand_min_z),
                link_names=[index.link_name, thumb.link_name],
                surface_link_names=[index.surface_link_name, thumb.surface_link_name],
                surface_indices=np.asarray([i, j], dtype=np.int64),
                score=float(score[item]),
                alignment=float(pair_alignment[item]),
            )
        )
    return pairs


def _seed_cache_keys(seed_pkl: Path | None) -> set[str]:
    if seed_pkl is None:
        return set()
    resolved = seed_pkl.resolve()
    return {str(resolved), resolved.name, resolved.stem}


def _hand_pair_from_faces(
    rank: int,
    index: HolderTriangles,
    thumb: HolderTriangles,
    whole_hand_min_z: float,
    index_face: int,
    thumb_face: int,
    cached_score: float = 0.0,
    cached_alignment: float = 0.0,
) -> HandPair:
    i = int(index_face)
    j = int(thumb_face)
    index_centers_all = index.triangles_w.mean(axis=1)
    thumb_centers_all = thumb.triangles_w.mean(axis=1)
    index_center = index_centers_all.mean(axis=0)
    thumb_center = thumb_centers_all.mean(axis=0)
    pinch_axis = thumb_center - index_center
    pinch_axis = pinch_axis / max(np.linalg.norm(pinch_axis), 1.0e-12)
    holder_centers = np.stack([index_center, thumb_center]).astype(np.float64)
    holder_min_z = float(min(np.min(index.triangles_w[:, :, 2]), np.min(thumb.triangles_w[:, :, 2])))
    center_bary = np.full((2, 3), 1.0 / 3.0, dtype=np.float64)
    points_w = np.stack([index_centers_all[i], thumb_centers_all[j]]).astype(np.float64)
    points_local = np.stack([index.triangles_local[i].mean(axis=0), thumb.triangles_local[j].mean(axis=0)]).astype(np.float64)
    return HandPair(
        rank=int(rank),
        points_w=points_w,
        normals_w=np.stack([index.normals_w[i], thumb.normals_w[j]]).astype(np.float64),
        points_local=points_local,
        normals_local=np.stack([index.normals_local[i], thumb.normals_local[j]]).astype(np.float64),
        holder_centers_w=holder_centers,
        holder_axis_w=pinch_axis.astype(np.float64),
        holder_min_z_w=holder_min_z,
        whole_hand_min_z_w=float(whole_hand_min_z),
        link_names=[index.link_name, thumb.link_name],
        surface_link_names=[index.surface_link_name, thumb.surface_link_name],
        surface_indices=np.asarray([i, j], dtype=np.int64),
        score=float(cached_score),
        alignment=float(cached_alignment),
        triangles_w=np.stack([index.triangles_w[i], thumb.triangles_w[j]]).astype(np.float64),
        triangles_local=np.stack([index.triangles_local[i], thumb.triangles_local[j]]).astype(np.float64),
        hand_barycentric_init=center_bary,
    )


def load_cached_triangle_hand_pairs(
    cache_path: Path,
    seed_pkl: Path | None,
    index: HolderTriangles,
    thumb: HolderTriangles,
    whole_hand_min_z: float,
    pair_limit: int,
) -> list[HandPair]:
    if seed_pkl is None:
        raise ValueError("--hand_triangle_pair_pkl requires --seed_pkl so the cache record can be selected.")
    if not cache_path.exists():
        raise FileNotFoundError(f"Hand triangle pair cache not found: {cache_path}")
    with cache_path.open("rb") as f:
        payload = pickle.load(f)
    records = payload.get("records", []) if isinstance(payload, dict) else []
    keys = _seed_cache_keys(seed_pkl)
    match = None
    for record in records:
        record_seed = record.get("seed_pkl") if isinstance(record, dict) else None
        if not record_seed:
            continue
        record_path = Path(str(record_seed)).expanduser()
        candidates = {str(record_path), record_path.name, record_path.stem}
        if record_path.is_absolute():
            candidates.add(str(record_path.resolve()))
        if keys & candidates:
            match = record
            break
    if match is None:
        raise KeyError(f"No cached holder triangle pairs for seed {seed_pkl} in {cache_path}")
    cached_pairs = list(match.get("triangle_pairs", []))
    if not cached_pairs:
        raise ValueError(f"Cached record for {seed_pkl} has no triangle_pairs.")
    hand_pairs = []
    selected_pairs = cached_pairs if int(pair_limit) <= 0 else cached_pairs[: max(1, int(pair_limit))]
    for rank, pair in enumerate(selected_pairs):
        if "surface_indices" in pair:
            face_ids = np.asarray(pair["surface_indices"], dtype=np.int64).reshape(-1)
            index_face, thumb_face = int(face_ids[0]), int(face_ids[1])
        else:
            index_face, thumb_face = int(pair["index_face"]), int(pair["thumb_face"])
        hand_pairs.append(
            _hand_pair_from_faces(
                rank,
                index,
                thumb,
                whole_hand_min_z,
                index_face,
                thumb_face,
                float(pair.get("score", 0.0)),
                float(pair.get("axis_alignment", pair.get("alignment", 0.0))),
            )
        )
    return hand_pairs


def sample_antipodal_face_pairs(mesh: MeshData, seed: int) -> list[FacePair]:
    rng = np.random.default_rng(seed)
    probs = mesh.face_areas / max(float(np.sum(mesh.face_areas)), 1.0e-12)
    f0 = rng.choice(len(mesh.face_areas), size=max(1, int(args_cli.object_pair_samples)), replace=True, p=probs)
    f1 = rng.choice(len(mesh.face_areas), size=max(1, int(args_cli.object_pair_samples)), replace=True, p=probs)
    candidates = {}
    for a, b in zip(f0, f1, strict=False):
        if int(a) == int(b):
            continue
        n0, n1 = mesh.face_normals[int(a)], mesh.face_normals[int(b)]
        opposite = -float(np.dot(n0, n1))
        if opposite < float(args_cli.opposite_normal_min):
            continue
        c0, c1 = mesh.triangles[int(a)].mean(axis=0), mesh.triangles[int(b)].mean(axis=0)
        width = float(np.linalg.norm(c1 - c0))
        if width <= 1.0e-8:
            continue
        score = (1.0 - opposite) - 0.001 * width
        key = (int(a), int(b))
        if key not in candidates or score < candidates[key][0]:
            candidates[key] = (score, opposite)
    if not candidates:
        raise RuntimeError("No antipodal face pairs sampled. Increase --object_pair_samples or lower --opposite_normal_min.")
    pairs = []
    for (a, b), (score, opposite) in sorted(candidates.items(), key=lambda item: item[1][0]):
        for face_ids in ((a, b), (b, a)):
            pairs.append(
                FacePair(
                    rank=len(pairs),
                    face_ids=np.asarray(face_ids, dtype=np.int64),
                    triangles=np.stack([mesh.triangles[face_ids[0]], mesh.triangles[face_ids[1]]]),
                    normals=np.stack([mesh.face_normals[face_ids[0]], mesh.face_normals[face_ids[1]]]),
                    score=float(score),
                    opposite_normal=float(opposite),
                )
            )
            if len(pairs) >= int(args_cli.antipodal_rank_pool):
                return pairs
    return pairs


def initial_scale_and_yaw(hand_pair: HandPair, face_pair: FacePair, base_rot: np.ndarray) -> tuple[float, float]:
    hand_axis = hand_pair.points_w[1] - hand_pair.points_w[0]
    object_axis = face_pair.triangles[1].mean(axis=0) - face_pair.triangles[0].mean(axis=0)
    scale = 1.0
    h_xy, o_xy = hand_axis[:2], (base_rot @ object_axis)[:2]
    yaw = 0.0 if np.linalg.norm(h_xy) <= 1.0e-8 or np.linalg.norm(o_xy) <= 1.0e-8 else math.atan2(h_xy[1], h_xy[0]) - math.atan2(o_xy[1], o_xy[0])
    return scale, yaw


def initial_scale_and_rotvec_3d(hand_pair: HandPair, face_pair: FacePair, base_rot: np.ndarray) -> tuple[float, np.ndarray]:
    hand_axis = hand_pair.points_w[1] - hand_pair.points_w[0]
    object_axis = face_pair.triangles[1].mean(axis=0) - face_pair.triangles[0].mean(axis=0)
    scale = 1.0
    object_axis_w0 = base_rot @ object_axis
    rotvec = rotation_vector_between_np(object_axis_w0, hand_axis)
    return scale, rotvec.astype(np.float64)


def object_scale_upper(mesh: MeshData) -> np.ndarray:
    upper = np.full((3,), float(args_cli.max_scale), dtype=np.float64)
    return np.maximum(float(args_cli.min_scale), upper).astype(np.float32)


def optimize_candidate(
    mesh: MeshData,
    support_vertices: np.ndarray,
    hand_pair: HandPair,
    face_pair: FacePair,
    base_pose: np.ndarray,
    seed: int,
) -> dict:
    dtype = torch.float32
    device = torch.device(args_cli.device)
    min_hand_z_lift = float(args_cli.min_hand_z_lift)
    max_hand_z_lift = float(args_cli.max_hand_z_lift)
    if max_hand_z_lift < min_hand_z_lift:
        raise ValueError(f"--max_hand_z_lift ({max_hand_z_lift}) must be >= --min_hand_z_lift ({min_hand_z_lift})")
    hand_z_lift_span = max_hand_z_lift - min_hand_z_lift
    base_pos = np.asarray(base_pose[:3], dtype=np.float64)
    base_rot = quat_wxyz_to_matrix(np.asarray(base_pose[3:7], dtype=np.float64))
    scale_upper_np = object_scale_upper(mesh)
    scale_upper_scalar = float(np.min(scale_upper_np))
    scale0, yaw0 = initial_scale_and_yaw(hand_pair, face_pair, base_rot)
    scale0 = float(np.clip(scale0, float(args_cli.min_scale), scale_upper_scalar))
    object_mid = face_pair.triangles.mean(axis=(0, 1))
    init_rot = rpy_matrix((0, 0, yaw0)) @ base_rot
    init_xy = hand_pair.points_w.mean(axis=0)[:2] - base_pos[:2] - (init_rot @ (object_mid * scale0))[:2]
    hand_points_t = torch.tensor(hand_pair.points_w, device=device, dtype=dtype)
    hand_normals_t = torch.tensor(hand_pair.normals_w, device=device, dtype=dtype)
    hand_triangles_t = torch.tensor(
        hand_pair.triangles_w if hand_pair.triangles_w is not None else np.repeat(hand_pair.points_w[:, None, :], 3, axis=1),
        device=device,
        dtype=dtype,
    )
    triangles_t = torch.tensor(face_pair.triangles, device=device, dtype=dtype)
    normals_t = torch.tensor(face_pair.normals, device=device, dtype=dtype)
    base_rot_t = torch.tensor(base_rot, device=device, dtype=dtype)
    base_pos_t = torch.tensor(base_pos, device=device, dtype=dtype)
    support_vertices_t = torch.tensor(support_vertices, device=device, dtype=dtype)
    scale_upper_t = torch.tensor(scale_upper_np, device=device, dtype=dtype)
    whole_hand_min_z_t = torch.tensor(float(hand_pair.whole_hand_min_z_w), device=device, dtype=dtype)
    best = None
    rng = np.random.default_rng(seed)
    for restart in range(max(1, int(args_cli.opt_restarts))):
        jitter = 0.05 * rng.standard_normal(3) if restart > 0 else np.zeros(3)
        log_scale = torch.tensor(np.log(scale0) + jitter, device=device, dtype=dtype, requires_grad=True)
        yaw = torch.tensor(yaw0 + (0.2 * rng.standard_normal() if restart > 0 else 0.0), device=device, dtype=dtype, requires_grad=True)
        xy = torch.tensor(init_xy + (0.01 * rng.standard_normal(2) if restart > 0 else 0.0), device=device, dtype=dtype, requires_grad=True)
        logits = torch.zeros((2, 3), device=device, dtype=dtype, requires_grad=True)
        hand_logits = torch.zeros((2, 3), device=device, dtype=dtype, requires_grad=True)
        opt_params = [log_scale, yaw, xy, logits, hand_logits]
        if hand_z_lift_span > 1.0e-9:
            init_lift = float(np.clip(0.0, min_hand_z_lift, max_hand_z_lift))
            init_frac = float(np.clip((init_lift - min_hand_z_lift) / hand_z_lift_span, 0.01, 0.99))
            z_lift_raw = torch.tensor(math.log(init_frac / (1.0 - init_frac)), device=device, dtype=dtype, requires_grad=True)
            opt_params.append(z_lift_raw)
        else:
            z_lift_raw = None
        opt = torch.optim.Adam(opt_params, lr=float(args_cli.opt_lr))
        last = None
        for _ in range(max(1, int(args_cli.opt_steps))):
            scale = torch.minimum(torch.exp(log_scale).clamp_min(float(args_cli.min_scale)), scale_upper_t)
            rot = yaw_matrix_torch(yaw) @ base_rot_t
            if z_lift_raw is None:
                hand_z_lift = torch.tensor(min_hand_z_lift, device=device, dtype=dtype)
            else:
                hand_z_lift = min_hand_z_lift + hand_z_lift_span * torch.sigmoid(z_lift_raw)
            hand_z_offset = torch.stack([torch.zeros_like(hand_z_lift), torch.zeros_like(hand_z_lift), hand_z_lift])
            bary = torch.softmax(logits, dim=1)
            hand_bary = torch.softmax(hand_logits, dim=1)
            local_contacts = (bary.unsqueeze(-1) * triangles_t).sum(dim=1)
            hand_contacts_base = (hand_bary.unsqueeze(-1) * hand_triangles_t).sum(dim=1)
            rel_contacts = (local_contacts * scale) @ rot.T
            object_lowest_rel = (support_vertices_t * scale) @ rot.T
            z = -torch.min(object_lowest_rel[:, 2])
            trans = torch.stack([base_pos_t[0] + xy[0], base_pos_t[1] + xy[1], z])
            object_contacts = rel_contacts + trans
            object_lowest_w = torch.zeros((), device=device, dtype=dtype)
            whole_hand_lowest_lifted_w = whole_hand_min_z_t + hand_z_lift
            bottom_violation = (
                object_lowest_w + float(args_cli.holder_object_bottom_margin) - whole_hand_lowest_lifted_w
            ).clamp_min(0.0)
            bottom_loss = bottom_violation * bottom_violation
            hand_contacts_lifted = hand_contacts_base + hand_z_offset.view(1, 3)
            target_contacts = hand_contacts_lifted + float(args_cli.placement_clearance) * hand_normals_t
            raw_normals = (normals_t / scale.view(1, 3)) @ rot.T
            object_normals = raw_normals / torch.linalg.vector_norm(raw_normals, dim=1, keepdim=True).clamp_min(1.0e-8)
            normal_alignment = torch.sum(hand_normals_t * (-object_normals), dim=1)
            contact_loss = torch.mean(torch.sum((object_contacts - target_contacts) ** 2, dim=1))
            normal_loss = torch.mean((1.0 - normal_alignment).clamp_min(0.0) ** 2)
            scale_reg = torch.mean((torch.log(scale) - math.log(scale0)) ** 2)
            centered = torch.log(scale) - torch.mean(torch.log(scale))
            anisotropy = torch.mean(centered * centered)
            loss = (
                float(args_cli.contact_weight) * contact_loss
                + float(args_cli.normal_weight) * normal_loss
                + float(args_cli.scale_regularization_weight) * scale_reg
                + float(args_cli.anisotropy_weight) * anisotropy
                + float(args_cli.holder_object_bottom_weight) * bottom_loss
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last = (
                loss,
                scale,
                rot,
                bary,
                hand_bary,
                object_contacts,
                object_normals,
                normal_alignment,
                translation,
                hand_z_lift,
                target_contacts,
                hand_contacts_lifted,
                object_lowest_w,
                whole_hand_lowest_lifted_w,
                bottom_violation,
                bottom_loss,
            )
        (
            loss,
            scale,
            rot,
            bary,
            hand_bary,
            object_contacts,
            object_normals,
            normal_alignment,
            trans,
            hand_z_lift,
            target_contacts,
            hand_contacts_lifted,
            object_lowest_w,
            whole_hand_lowest_lifted_w,
            bottom_violation,
            bottom_loss,
        ) = last
        contact_error = torch.linalg.vector_norm(object_contacts - target_contacts, dim=1)
        score = float(loss.detach().cpu().item())
        if best is None or score < best["score"]:
            best = {
                "score": score,
                "scale": scale.detach().cpu().numpy().astype(np.float64),
                "rot": rot.detach().cpu().numpy().astype(np.float64),
                "bary": bary.detach().cpu().numpy().astype(np.float64),
                "hand_bary": hand_bary.detach().cpu().numpy().astype(np.float64),
                "object_contacts_w": object_contacts.detach().cpu().numpy().astype(np.float64),
                "object_normals_w": object_normals.detach().cpu().numpy().astype(np.float64),
                "normal_alignment": normal_alignment.detach().cpu().numpy().astype(np.float64),
                "contact_error": contact_error.detach().cpu().numpy().astype(np.float64),
                "translation_w": trans.detach().cpu().numpy().astype(np.float64),
                "target_contacts_w": target_contacts.detach().cpu().numpy().astype(np.float64),
                "hand_contacts_w": hand_contacts_lifted.detach().cpu().numpy().astype(np.float64),
                "hand_z_lift": float(hand_z_lift.detach().cpu().item()),
                "object_lowest_w": float(object_lowest_w.detach().cpu().item()),
                "whole_hand_lowest_lifted_w": float(whole_hand_lowest_lifted_w.detach().cpu().item()),
                "holder_object_bottom_violation": float(bottom_violation.detach().cpu().item()),
                "holder_object_bottom_loss": float(bottom_loss.detach().cpu().item()),
                "yaw": float(yaw.detach().cpu().item()),
            }
    rot_np = best["rot"]
    quat = quat_wxyz_from_matrix(rot_np)
    pos_w = best["translation_w"]
    object_vertices_w = (mesh.vertices * best["scale"]) @ rot_np.T + pos_w
    object_support_vertices_w = (support_vertices * best["scale"]) @ rot_np.T + pos_w
    bbox_min = object_vertices_w.min(axis=0)
    bbox_max = object_vertices_w.max(axis=0)
    object_visual_lowest_w = float(np.min(object_vertices_w[:, 2]))
    object_support_lowest_w = float(np.min(object_support_vertices_w[:, 2]))
    contact_error_max = float(np.max(best["contact_error"]))
    normal_min = float(np.min(best["normal_alignment"]))
    max_extent = float(np.max(bbox_max - bbox_min))
    holder_object_bottom_clearance = float(best["whole_hand_lowest_lifted_w"] - best["object_lowest_w"])
    holder_bottom_ok = holder_object_bottom_clearance >= float(args_cli.holder_object_bottom_margin)
    feasible = (
        contact_error_max <= float(args_cli.surface_contact_tolerance)
        and normal_min >= float(args_cli.min_normal_alignment)
        and holder_bottom_ok
    )
    reject_reason = (
        "ok"
        if feasible
        else (
            "contact_error"
            if contact_error_max > float(args_cli.surface_contact_tolerance)
            else (
                "normal_alignment"
                if normal_min < float(args_cli.min_normal_alignment)
                else "holder_object_bottom"
            )
        )
    )
    return {
        "score": float(best["score"]),
        "quality_score": -float(best["score"]),
        "feasible": bool(feasible),
        "reject_reason": reject_reason,
        "object_scale": best["scale"].astype(np.float32),
        "object_pose_world": np.concatenate([pos_w, quat]).astype(np.float32),
        "object_pose_env": np.concatenate([pos_w, quat]).astype(np.float32),
        "object_bbox_world_min": bbox_min.astype(np.float32),
        "object_bbox_world_max": bbox_max.astype(np.float32),
        "object_extent_world": (bbox_max - bbox_min).astype(np.float32),
        "pose_yaw": float(best["yaw"]),
        "hand_z_lift": float(best["hand_z_lift"]),
        "hand_root_z_lift": float(best["hand_z_lift"]),
        "holder_lowest_world": float(hand_pair.holder_min_z_w),
        "holder_lowest_lifted_world": float(hand_pair.holder_min_z_w + best["hand_z_lift"]),
        "whole_hand_lowest_world": float(hand_pair.whole_hand_min_z_w),
        "whole_hand_lowest_lifted_world": float(best["whole_hand_lowest_lifted_w"]),
        "object_lowest_world": float(object_support_lowest_w),
        "object_support_lowest_world": float(object_support_lowest_w),
        "object_visual_lowest_world": float(object_visual_lowest_w),
        "holder_object_bottom_clearance": float(holder_object_bottom_clearance),
        "holder_object_bottom_margin": float(args_cli.holder_object_bottom_margin),
        "holder_object_bottom_violation": float(best["holder_object_bottom_violation"]),
        "holder_object_bottom_loss": float(best["holder_object_bottom_loss"]),
        "hand_contact_barycentric": best["hand_bary"].astype(np.float32),
        "hand_contact_world_points": best["hand_contacts_w"].astype(np.float32),
        "surface_contact_barycentric": best["bary"].astype(np.float32),
        "surface_contact_local_points": (best["bary"][:, :, None] * face_pair.triangles).sum(axis=1).astype(np.float32),
        "surface_contact_world_points": best["object_contacts_w"].astype(np.float32),
        "target_contact_world_points": best["target_contacts_w"].astype(np.float32),
        "surface_contact_error": contact_error_max,
        "surface_contact_error_per_point": best["contact_error"].astype(np.float32),
        "normal_alignment": best["normal_alignment"].astype(np.float32),
        "object_normals_world": best["object_normals_w"].astype(np.float32),
        "optimization_loss": float(best["score"]),
    }


def optimize_candidate_batch(
    mesh: MeshData,
    support_vertices: np.ndarray,
    tasks: list[tuple[HandPair, FacePair]],
    base_pose: np.ndarray,
    seed: int,
) -> list[dict]:
    dtype = torch.float32
    device = torch.device(args_cli.device)
    batch_size = len(tasks)
    min_hand_z_lift = float(args_cli.min_hand_z_lift)
    max_hand_z_lift = float(args_cli.max_hand_z_lift)
    if max_hand_z_lift < min_hand_z_lift:
        raise ValueError(f"--max_hand_z_lift ({max_hand_z_lift}) must be >= --min_hand_z_lift ({min_hand_z_lift})")
    hand_z_lift_span = max_hand_z_lift - min_hand_z_lift

    base_pos = np.asarray(base_pose[:3], dtype=np.float64)
    base_rot = quat_wxyz_to_matrix(np.asarray(base_pose[3:7], dtype=np.float64))
    base_rot_t = torch.tensor(base_rot, device=device, dtype=dtype)
    support_vertices_t = torch.tensor(support_vertices, device=device, dtype=dtype)
    scale_upper_np = object_scale_upper(mesh)
    scale_upper_t = torch.tensor(scale_upper_np, device=device, dtype=dtype)
    scale_upper_scalar = float(np.min(scale_upper_np))

    scale0_np = np.empty((batch_size, 3), dtype=np.float32)
    rotvec0_np = np.empty((batch_size, 3), dtype=np.float32)
    init_translation_np = np.empty((batch_size, 3), dtype=np.float32)
    hand_points_np = np.empty((batch_size, 2, 3), dtype=np.float32)
    hand_normals_np = np.empty((batch_size, 2, 3), dtype=np.float32)
    hand_triangles_np = np.empty((batch_size, 2, 3, 3), dtype=np.float32)
    triangles_np = np.empty((batch_size, 2, 3, 3), dtype=np.float32)
    normals_np = np.empty((batch_size, 2, 3), dtype=np.float32)
    whole_hand_min_z_np = np.empty((batch_size,), dtype=np.float32)

    for idx, (hand_pair, face_pair) in enumerate(tasks):
        scale0, rotvec0 = initial_scale_and_rotvec_3d(hand_pair, face_pair, base_rot)
        scale0 = float(np.clip(scale0, float(args_cli.min_scale), scale_upper_scalar))
        object_mid = face_pair.triangles.mean(axis=(0, 1))
        init_rot = so3_exp_map_np(rotvec0) @ base_rot
        init_translation = hand_pair.points_w.mean(axis=0) - (init_rot @ (object_mid * scale0))
        scale0_np[idx, :] = np.float32(scale0)
        rotvec0_np[idx, :] = rotvec0.astype(np.float32)
        init_translation_np[idx, :] = init_translation.astype(np.float32)
        hand_points_np[idx] = hand_pair.points_w.astype(np.float32)
        hand_normals_np[idx] = hand_pair.normals_w.astype(np.float32)
        hand_triangles_np[idx] = (
            hand_pair.triangles_w
            if hand_pair.triangles_w is not None
            else np.repeat(hand_pair.points_w[:, None, :], 3, axis=1)
        ).astype(np.float32)
        triangles_np[idx] = face_pair.triangles.astype(np.float32)
        normals_np[idx] = face_pair.normals.astype(np.float32)
        whole_hand_min_z_np[idx] = np.float32(hand_pair.whole_hand_min_z_w)

    scale0_t = torch.tensor(scale0_np, device=device, dtype=dtype)
    hand_points_t = torch.tensor(hand_points_np, device=device, dtype=dtype)
    hand_normals_t = torch.tensor(hand_normals_np, device=device, dtype=dtype)
    hand_triangles_t = torch.tensor(hand_triangles_np, device=device, dtype=dtype)
    triangles_t = torch.tensor(triangles_np, device=device, dtype=dtype)
    normals_t = torch.tensor(normals_np, device=device, dtype=dtype)
    whole_hand_min_z_t = torch.tensor(whole_hand_min_z_np, device=device, dtype=dtype)

    best_items: list[dict | None] = [None] * batch_size
    rng = np.random.default_rng(seed)

    for restart in range(max(1, int(args_cli.opt_restarts))):
        logit_jitter = 0.05 * rng.standard_normal((batch_size, 2, 3)) if restart > 0 else np.zeros((batch_size, 2, 3))
        hand_logit_jitter = 0.05 * rng.standard_normal((batch_size, 2, 3)) if restart > 0 else np.zeros((batch_size, 2, 3))
        logits = torch.tensor(logit_jitter, device=device, dtype=dtype, requires_grad=True)
        hand_logits = torch.tensor(hand_logit_jitter, device=device, dtype=dtype, requires_grad=True)
        opt_params = [logits, hand_logits]

        opt = torch.optim.Adam(opt_params, lr=float(args_cli.opt_lr))
        last = None
        for _ in range(max(1, int(args_cli.opt_steps))):
            hand_z_lift = torch.full((batch_size,), min_hand_z_lift, device=device, dtype=dtype)
            hand_z_offset = torch.stack([torch.zeros_like(hand_z_lift), torch.zeros_like(hand_z_lift), hand_z_lift], dim=1)
            bary = torch.softmax(logits, dim=2)
            hand_bary = torch.softmax(hand_logits, dim=2)
            local_contacts = (bary.unsqueeze(-1) * triangles_t).sum(dim=2)
            hand_contacts_base = (hand_bary.unsqueeze(-1) * hand_triangles_t).sum(dim=2)
            object_axis = local_contacts[:, 1, :] - local_contacts[:, 0, :]
            hand_axis = hand_contacts_base[:, 1, :] - hand_contacts_base[:, 0, :]
            object_axis_len = torch.linalg.vector_norm(object_axis, dim=1).clamp_min(1.0e-8)
            hand_axis_len = torch.linalg.vector_norm(hand_axis, dim=1)
            uniform_scale = (hand_axis_len / object_axis_len).clamp(float(args_cli.min_scale), float(torch.min(scale_upper_t).item()))
            uniform_scale = torch.nan_to_num(
                uniform_scale,
                nan=1.0,
                posinf=float(torch.min(scale_upper_t).item()),
                neginf=float(args_cli.min_scale),
            )
            scale = uniform_scale[:, None].expand(-1, 3)
            hand_contacts_lifted = hand_contacts_base + hand_z_offset[:, None, :]
            rot = procrustes_rotation_with_antipodal_normals_torch(
                src_points=local_contacts * scale[:, None, :],
                dst_points=hand_contacts_lifted,
                src_normals=normals_t,
                hand_normals=hand_normals_t,
                normal_weight=float(args_cli.normal_weight),
            )
            local_contact_center = torch.mean(local_contacts * scale[:, None, :], dim=1)
            hand_contact_center = torch.mean(hand_contacts_lifted, dim=1)
            translation = hand_contact_center - torch.bmm(local_contact_center[:, None, :], rot.transpose(1, 2)).squeeze(1)
            rel_contacts = torch.bmm(local_contacts * scale[:, None, :], rot.transpose(1, 2))
            object_support_vertices_w = torch.bmm(support_vertices_t.unsqueeze(0) * scale[:, None, :], rot.transpose(1, 2)) + translation[:, None, :]
            object_lowest_w = torch.min(object_support_vertices_w[:, :, 2], dim=1).values
            object_contacts = rel_contacts + translation[:, None, :]
            whole_hand_lowest_lifted_w = whole_hand_min_z_t + hand_z_lift
            bottom_violation = (
                object_lowest_w + float(args_cli.holder_object_bottom_margin) - whole_hand_lowest_lifted_w
            ).clamp_min(0.0)
            bottom_loss = bottom_violation * bottom_violation
            target_contacts = hand_contacts_lifted + float(args_cli.placement_clearance) * hand_normals_t
            raw_normals = torch.bmm(normals_t / scale[:, None, :], rot.transpose(1, 2))
            object_normals = raw_normals / torch.linalg.vector_norm(raw_normals, dim=2, keepdim=True).clamp_min(1.0e-8)
            normal_alignment = torch.sum(hand_normals_t * (-object_normals), dim=2)
            contact_loss = torch.mean(torch.sum((object_contacts - target_contacts) ** 2, dim=2), dim=1)
            normal_loss = torch.mean((1.0 - normal_alignment).clamp_min(0.0) ** 2, dim=1)
            scale_reg = torch.mean((torch.log(scale) - torch.log(scale0_t)) ** 2, dim=1)
            anisotropy = torch.zeros_like(scale_reg)
            loss_vec = (
                float(args_cli.contact_weight) * contact_loss
                + float(args_cli.normal_weight) * normal_loss
                + float(args_cli.scale_regularization_weight) * scale_reg
                + float(args_cli.anisotropy_weight) * anisotropy
                + float(args_cli.holder_object_bottom_weight) * bottom_loss
            )
            opt.zero_grad(set_to_none=True)
            loss_vec.sum().backward()
            opt.step()
            last = (
                loss_vec,
                scale,
                rot,
                bary,
                hand_bary,
                object_contacts,
                object_normals,
                normal_alignment,
                translation,
                hand_z_lift,
                target_contacts,
                hand_contacts_lifted,
                object_lowest_w,
                whole_hand_lowest_lifted_w,
                bottom_violation,
                bottom_loss,
                rot,
            )

        (
            loss_vec,
            scale,
            rot,
            bary,
            hand_bary,
            object_contacts,
            object_normals,
            normal_alignment,
            trans,
            hand_z_lift,
            target_contacts,
            hand_contacts_lifted,
            object_lowest_w,
            whole_hand_lowest_lifted_w,
            bottom_violation,
            bottom_loss,
            rot_for_rotvec,
        ) = last
        contact_error = torch.linalg.vector_norm(object_contacts - target_contacts, dim=2)

        score_np = loss_vec.detach().cpu().numpy()
        rot_np = rot.detach().cpu().numpy().astype(np.float64)
        delta_rot_np = np.matmul(rot_np, base_rot.T)
        arrays = {
            "scale": scale.detach().cpu().numpy().astype(np.float64),
            "rot": rot_np,
            "bary": bary.detach().cpu().numpy().astype(np.float64),
            "hand_bary": hand_bary.detach().cpu().numpy().astype(np.float64),
            "object_contacts_w": object_contacts.detach().cpu().numpy().astype(np.float64),
            "object_normals_w": object_normals.detach().cpu().numpy().astype(np.float64),
            "normal_alignment": normal_alignment.detach().cpu().numpy().astype(np.float64),
            "contact_error": contact_error.detach().cpu().numpy().astype(np.float64),
            "translation_w": trans.detach().cpu().numpy().astype(np.float64),
            "target_contacts_w": target_contacts.detach().cpu().numpy().astype(np.float64),
            "hand_contacts_w": hand_contacts_lifted.detach().cpu().numpy().astype(np.float64),
            "hand_z_lift": hand_z_lift.detach().cpu().numpy(),
            "object_lowest_w": object_lowest_w.detach().cpu().numpy(),
            "whole_hand_lowest_lifted_w": whole_hand_lowest_lifted_w.detach().cpu().numpy(),
            "holder_object_bottom_violation": bottom_violation.detach().cpu().numpy(),
            "holder_object_bottom_loss": bottom_loss.detach().cpu().numpy(),
            "rotvec": np.stack([rotation_matrix_to_rotvec_np(delta_rot) for delta_rot in delta_rot_np]),
        }
        for idx in range(batch_size):
            score = float(score_np[idx])
            if best_items[idx] is None or score < float(best_items[idx]["score"]):
                best_items[idx] = {
                    "score": score,
                    "scale": arrays["scale"][idx],
                    "rot": arrays["rot"][idx],
                    "bary": arrays["bary"][idx],
                    "hand_bary": arrays["hand_bary"][idx],
                    "object_contacts_w": arrays["object_contacts_w"][idx],
                    "object_normals_w": arrays["object_normals_w"][idx],
                    "normal_alignment": arrays["normal_alignment"][idx],
                    "contact_error": arrays["contact_error"][idx],
                    "translation_w": arrays["translation_w"][idx],
                    "target_contacts_w": arrays["target_contacts_w"][idx],
                    "hand_contacts_w": arrays["hand_contacts_w"][idx],
                    "hand_z_lift": float(arrays["hand_z_lift"][idx]),
                    "object_lowest_w": float(arrays["object_lowest_w"][idx]),
                    "whole_hand_lowest_lifted_w": float(arrays["whole_hand_lowest_lifted_w"][idx]),
                    "holder_object_bottom_violation": float(arrays["holder_object_bottom_violation"][idx]),
                    "holder_object_bottom_loss": float(arrays["holder_object_bottom_loss"][idx]),
                    "rotvec": arrays["rotvec"][idx].astype(np.float64),
                }

    results = []
    for idx, ((hand_pair, face_pair), best) in enumerate(zip(tasks, best_items, strict=True)):
        if best is None:
            raise RuntimeError(f"Batch optimizer produced no result for item {idx}.")
        rot_np = best["rot"]
        quat = quat_wxyz_from_matrix(rot_np)
        pos_w_before_normalization = np.asarray(best["translation_w"], dtype=np.float64)
        object_vertices_w_before_normalization = (mesh.vertices * best["scale"]) @ rot_np.T + pos_w_before_normalization
        object_support_vertices_w_before_normalization = (support_vertices * best["scale"]) @ rot_np.T + pos_w_before_normalization
        object_lowest_before_normalization = float(np.min(object_support_vertices_w_before_normalization[:, 2]))
        bottom_normalization_delta_z = -object_lowest_before_normalization
        bottom_delta = np.asarray([0.0, 0.0, bottom_normalization_delta_z], dtype=np.float64)
        pos_w = pos_w_before_normalization + bottom_delta
        object_vertices_w = object_vertices_w_before_normalization + bottom_delta.reshape(1, 3)
        object_support_vertices_w = object_support_vertices_w_before_normalization + bottom_delta.reshape(1, 3)
        total_hand_z_lift = float(best["hand_z_lift"] + bottom_normalization_delta_z)
        whole_hand_lowest_before_normalization = float(best["whole_hand_lowest_lifted_w"])
        whole_hand_lowest_lifted_w = float(whole_hand_lowest_before_normalization + bottom_normalization_delta_z)
        object_lowest_w = float(np.min(object_support_vertices_w[:, 2]))
        object_visual_lowest_w = float(np.min(object_vertices_w[:, 2]))
        hand_contacts_w = np.asarray(best["hand_contacts_w"], dtype=np.float64) + bottom_delta.reshape(1, 3)
        target_contacts_w = np.asarray(best["target_contacts_w"], dtype=np.float64) + bottom_delta.reshape(1, 3)
        object_contacts_w = np.asarray(best["object_contacts_w"], dtype=np.float64) + bottom_delta.reshape(1, 3)
        bbox_min = object_vertices_w.min(axis=0)
        bbox_max = object_vertices_w.max(axis=0)
        contact_error_max = float(np.max(best["contact_error"]))
        normal_min = float(np.min(best["normal_alignment"]))
        max_extent = float(np.max(bbox_max - bbox_min))
        holder_object_bottom_clearance = float(whole_hand_lowest_lifted_w - object_lowest_w)
        holder_bottom_ok = holder_object_bottom_clearance >= float(args_cli.holder_object_bottom_margin)
        feasible = (
            contact_error_max <= float(args_cli.surface_contact_tolerance)
            and normal_min >= float(args_cli.min_normal_alignment)
            and holder_bottom_ok
        )
        reject_reason = (
            "ok"
            if feasible
            else (
                "contact_error"
                if contact_error_max > float(args_cli.surface_contact_tolerance)
                else (
                    "normal_alignment"
                    if normal_min < float(args_cli.min_normal_alignment)
                    else "holder_object_bottom"
                )
            )
        )
        results.append(
            {
                "score": float(best["score"]),
                "quality_score": -float(best["score"]),
                "feasible": bool(feasible),
                "reject_reason": reject_reason,
                "object_scale": best["scale"].astype(np.float32),
                "object_pose_world": np.concatenate([pos_w, quat]).astype(np.float32),
                "object_pose_env": np.concatenate([pos_w, quat]).astype(np.float32),
                "object_bbox_world_min": bbox_min.astype(np.float32),
                "object_bbox_world_max": bbox_max.astype(np.float32),
                "object_extent_world": (bbox_max - bbox_min).astype(np.float32),
                "object_pose_world_before_bottom_normalization": np.concatenate([pos_w_before_normalization, quat]).astype(np.float32),
                "object_pose_env_before_bottom_normalization": np.concatenate([pos_w_before_normalization, quat]).astype(np.float32),
                "object_lowest_world_before_bottom_normalization": float(object_lowest_before_normalization),
                "object_visual_lowest_world_before_bottom_normalization": float(np.min(object_vertices_w_before_normalization[:, 2])),
                "whole_hand_lowest_lifted_world_before_bottom_normalization": float(whole_hand_lowest_before_normalization),
                "bottom_normalization_delta_z": float(bottom_normalization_delta_z),
                "pose_yaw": float(matrix_yaw_np(rot_np)),
                "pose_rotvec": np.asarray(best["rotvec"], dtype=np.float32),
                "object_pose_optimization_dof": "6dof",
                "hand_z_lift": float(total_hand_z_lift),
                "hand_root_z_lift": float(total_hand_z_lift),
                "relative_hand_z_lift": float(best["hand_z_lift"]),
                "holder_lowest_world": float(hand_pair.holder_min_z_w),
                "holder_lowest_lifted_world": float(hand_pair.holder_min_z_w + total_hand_z_lift),
                "whole_hand_lowest_world": float(hand_pair.whole_hand_min_z_w),
                "whole_hand_lowest_lifted_world": float(whole_hand_lowest_lifted_w),
                "object_lowest_world": float(object_lowest_w),
                "object_support_lowest_world": float(object_lowest_w),
                "object_visual_lowest_world": float(object_visual_lowest_w),
                "holder_object_bottom_clearance": float(holder_object_bottom_clearance),
                "holder_object_bottom_margin": float(args_cli.holder_object_bottom_margin),
                "holder_object_bottom_violation": float(best["holder_object_bottom_violation"]),
                "holder_object_bottom_loss": float(best["holder_object_bottom_loss"]),
                "hand_contact_barycentric": best["hand_bary"].astype(np.float32),
                "hand_contact_world_points": hand_contacts_w.astype(np.float32),
                "surface_contact_barycentric": best["bary"].astype(np.float32),
                "surface_contact_local_points": (best["bary"][:, :, None] * face_pair.triangles).sum(axis=1).astype(np.float32),
                "surface_contact_world_points": object_contacts_w.astype(np.float32),
                "target_contact_world_points": target_contacts_w.astype(np.float32),
                "surface_contact_error": contact_error_max,
                "surface_contact_error_per_point": best["contact_error"].astype(np.float32),
                "normal_alignment": best["normal_alignment"].astype(np.float32),
                "object_normals_world": best["object_normals_w"].astype(np.float32),
                "optimization_loss": float(best["score"]),
            }
        )
    return results


def candidate_sort_key(item: dict) -> tuple[int, float]:
    return (0 if bool(item["result"].get("feasible", False)) else 1, float(item["result"]["score"]))


def build_candidate_record(
    rank: int,
    item: dict,
    model: RobotModel,
    q_values: np.ndarray,
    target_action: np.ndarray,
    obj_path: Path,
    object_collision_info: dict,
    joint_names: list[str],
    fixed_hand_joint_names: list[str],
    robot_root_pose: np.ndarray,
    hand_root_link: str,
) -> dict:
    result = item["result"]
    hand_pair: HandPair = item["hand_pair"]
    face_pair: FacePair = item["face_pair"]
    base_robot_root_pose = np.asarray(robot_root_pose, dtype=np.float32).reshape(7)
    hand_z_lift = float(result.get("hand_z_lift", 0.0))
    hand_z_offset = np.asarray([0.0, 0.0, hand_z_lift], dtype=np.float32)
    robot_root_pose = base_robot_root_pose.copy()
    robot_root_pose[2] += np.float32(hand_z_lift)
    lifted_contact_points = np.asarray(
        result.get("hand_contact_world_points", np.asarray(hand_pair.points_w, dtype=np.float32) + hand_z_offset.reshape(1, 3)),
        dtype=np.float32,
    )
    lifted_holder_centers = np.asarray(hand_pair.holder_centers_w, dtype=np.float32) + hand_z_offset.reshape(1, 3)
    hand_bary = np.asarray(result.get("hand_contact_barycentric", hand_pair.hand_barycentric_init), dtype=np.float32)
    if hand_pair.triangles_local is not None and hand_bary.size:
        hand_local_points = (hand_bary[:, :, None] * np.asarray(hand_pair.triangles_local, dtype=np.float32)).sum(axis=1)
    else:
        hand_local_points = np.asarray(hand_pair.points_local, dtype=np.float32)
    q_flat = np.asarray(q_values, dtype=np.float32).reshape(-1)
    q_by_name = {name: float(q_flat[idx]) for idx, name in enumerate(joint_names) if idx < q_flat.size}
    fk = forward_kinematics(model, q_by_name, robot_root_pose.astype(np.float64))
    if hand_root_link in fk:
        hand_root_transform = fk[hand_root_link]
    else:
        hand_root_transform = pose_wxyz_to_matrix(robot_root_pose)
    hand_base_transform = fk.get("base_hand", hand_root_transform)
    hand_root_pose = pose_wxyz_from_matrix(hand_root_transform).astype(np.float32)
    hand_root_transform = hand_root_transform.astype(np.float32)
    hand_base_pose = pose_wxyz_from_matrix(hand_base_transform).astype(np.float32)
    hand_base_transform = hand_base_transform.astype(np.float32)
    hand_only_q = np.asarray([q_by_name.get(name, 0.0) for name in fixed_hand_joint_names], dtype=np.float32)
    return {
        "candidate_rank": int(rank),
        "score": float(result["score"]),
        "quality_score": float(result["quality_score"]),
        "feasible": bool(result["feasible"]),
        "reject_reason": str(result["reject_reason"]),
        "object_mesh_path": str(obj_path),
        **object_collision_info,
        "object_scale": np.asarray(result["object_scale"], dtype=np.float32),
        "object_pose_world": np.asarray(result["object_pose_world"], dtype=np.float32),
        "object_pose_env": np.asarray(result["object_pose_env"], dtype=np.float32),
        "object_bbox_world_min": np.asarray(result["object_bbox_world_min"], dtype=np.float32),
        "object_bbox_world_max": np.asarray(result["object_bbox_world_max"], dtype=np.float32),
        "object_extent_world": np.asarray(result["object_extent_world"], dtype=np.float32),
        "object_pose_optimization_dof": str(result.get("object_pose_optimization_dof", "6dof")),
        "object_pose_world_before_bottom_normalization": np.asarray(
            result.get("object_pose_world_before_bottom_normalization", result["object_pose_world"]),
            dtype=np.float32,
        ),
        "object_pose_env_before_bottom_normalization": np.asarray(
            result.get("object_pose_env_before_bottom_normalization", result["object_pose_env"]),
            dtype=np.float32,
        ),
        "object_lowest_world_before_bottom_normalization": float(
            result.get("object_lowest_world_before_bottom_normalization", result["object_lowest_world"])
        ),
        "object_support_lowest_world_before_bottom_normalization": float(
            result.get("object_lowest_world_before_bottom_normalization", result["object_lowest_world"])
        ),
        "object_visual_lowest_world_before_bottom_normalization": float(
            result.get(
                "object_visual_lowest_world_before_bottom_normalization",
                result.get("object_lowest_world_before_bottom_normalization", result["object_lowest_world"]),
            )
        ),
        "whole_hand_lowest_lifted_world_before_bottom_normalization": float(
            result.get("whole_hand_lowest_lifted_world_before_bottom_normalization", result["whole_hand_lowest_lifted_world"])
        ),
        "bottom_normalization_delta_z": float(result.get("bottom_normalization_delta_z", 0.0)),
        "pose_yaw": float(result["pose_yaw"]),
        "pose_rotvec": np.asarray(result.get("pose_rotvec", np.zeros(3, dtype=np.float32)), dtype=np.float32),
        "hand_candidate_rank": int(hand_pair.rank),
        "antipodal_candidate_rank": int(face_pair.rank),
        "joint_names": list(joint_names),
        "control_joint_names": list(REPLAY_CONTROL_JOINT_NAMES),
        "base_robot_root_pose_world": base_robot_root_pose,
        "base_robot_root_pose_env": base_robot_root_pose,
        "robot_root_pose_world": robot_root_pose,
        "robot_root_pose_env": robot_root_pose,
        "full_robot_root_pose_world": robot_root_pose,
        "full_robot_root_pose_env": robot_root_pose,
        "hand_root_link": str(hand_root_link),
        "hand_root_pose_world": hand_root_pose,
        "hand_root_pose_env": hand_root_pose,
        "hand_root_transform_world": hand_root_transform,
        "hand_root_transform_env": hand_root_transform,
        "hand_base_pose_world": hand_base_pose,
        "hand_base_pose_env": hand_base_pose,
        "hand_base_transform_world": hand_base_transform,
        "hand_base_transform_env": hand_base_transform,
        "hand_only_urdf": str(FIXED_HAND_URDF),
        "hand_only_joint_names": list(fixed_hand_joint_names),
        "hand_only_q": hand_only_q,
        "hand_z_lift": float(hand_z_lift),
        "hand_root_z_lift": float(hand_z_lift),
        "relative_hand_z_lift": float(result.get("relative_hand_z_lift", hand_z_lift)),
        "current_all_joint_values": np.asarray(q_values, dtype=np.float32).reshape(-1),
        "target_all_joint_values": np.asarray(q_values, dtype=np.float32).reshape(-1),
        "target_action": np.asarray(target_action, dtype=np.float32).reshape(-1),
        "hand_configuration": {
            "joint_names": list(joint_names),
            "control_joint_names": list(REPLAY_CONTROL_JOINT_NAMES),
            "robot_root_pose_world": robot_root_pose,
            "robot_root_pose_env": robot_root_pose,
            "full_robot_root_pose_world": robot_root_pose,
            "full_robot_root_pose_env": robot_root_pose,
            "hand_root_link": str(hand_root_link),
            "hand_root_pose_world": hand_root_pose,
            "hand_root_pose_env": hand_root_pose,
            "hand_root_transform_world": hand_root_transform,
            "hand_root_transform_env": hand_root_transform,
            "hand_base_pose_world": hand_base_pose,
            "hand_base_pose_env": hand_base_pose,
            "hand_base_transform_world": hand_base_transform,
            "hand_base_transform_env": hand_base_transform,
            "hand_only_urdf": str(FIXED_HAND_URDF),
            "hand_only_joint_names": list(fixed_hand_joint_names),
            "hand_only_q": hand_only_q,
            "current_all_joint_values": np.asarray(q_values, dtype=np.float32),
            "target_all_joint_values": np.asarray(q_values, dtype=np.float32),
            "target_action": np.asarray(target_action, dtype=np.float32).reshape(1, -1),
        },
        "hand_pose_configuration": {
            "format": "fingereye.leap_hand_fixed_candidate_pose.v1",
            "robot_urdf": str(FIXED_HAND_URDF),
            "full_robot_urdf": str(HAND_URDF),
            "hand_root_link": str(hand_root_link),
            "joint_names": list(fixed_hand_joint_names),
            "q": hand_only_q,
            "hand_root_pose_world": hand_root_pose,
            "hand_root_pose_env": hand_root_pose,
            "hand_root_transform_world": hand_root_transform,
            "hand_root_transform_env": hand_root_transform,
            "hand_base_pose_world": hand_base_pose,
            "hand_base_pose_env": hand_base_pose,
            "hand_base_transform_world": hand_base_transform,
            "hand_base_transform_env": hand_base_transform,
            "full_robot_root_pose_world": robot_root_pose,
            "full_robot_root_pose_env": robot_root_pose,
            "record_full_joint_names": list(joint_names),
            "record_full_q": q_flat,
            "hand_root_z_lift": float(hand_z_lift),
        },
        "contact_link_names": list(hand_pair.link_names),
        "contact_surface_link_names": list(hand_pair.surface_link_names),
        "contact_points_world": lifted_contact_points,
        "contact_points_env": lifted_contact_points,
        "hand_surface_normals_world": np.asarray(hand_pair.normals_w, dtype=np.float32),
        "hand_contact_barycentric": hand_bary,
        "hand_surface_triangles_world": np.asarray(hand_pair.triangles_w, dtype=np.float32) if hand_pair.triangles_w is not None else np.empty((0, 3, 3), dtype=np.float32),
        "hand_surface_triangles_local": np.asarray(hand_pair.triangles_local, dtype=np.float32) if hand_pair.triangles_local is not None else np.empty((0, 3, 3), dtype=np.float32),
        "hand_local_points": hand_local_points.astype(np.float32),
        "contact_local_points": hand_local_points.astype(np.float32),
        "contact_local_normals": np.asarray(hand_pair.normals_local, dtype=np.float32),
        "hand_surface_indices": np.asarray(hand_pair.surface_indices, dtype=np.int64),
        "holder_centers_world": lifted_holder_centers,
        "holder_centers_env": lifted_holder_centers,
        "holder_center_axis_world": np.asarray(hand_pair.holder_axis_w, dtype=np.float32),
        "holder_center_axis_env": np.asarray(hand_pair.holder_axis_w, dtype=np.float32),
        "holder_lowest_world": float(result["holder_lowest_world"]),
        "holder_lowest_lifted_world": float(result["holder_lowest_lifted_world"]),
        "whole_hand_lowest_world": float(result["whole_hand_lowest_world"]),
        "whole_hand_lowest_lifted_world": float(result["whole_hand_lowest_lifted_world"]),
        "object_lowest_world": float(result["object_lowest_world"]),
        "object_support_lowest_world": float(result.get("object_support_lowest_world", result["object_lowest_world"])),
        "object_visual_lowest_world": float(result.get("object_visual_lowest_world", result["object_lowest_world"])),
        "holder_object_bottom_clearance": float(result["holder_object_bottom_clearance"]),
        "holder_object_bottom_margin": float(result["holder_object_bottom_margin"]),
        "holder_object_bottom_violation": float(result["holder_object_bottom_violation"]),
        "hand_pair_alignment": float(hand_pair.alignment),
        "hand_pair_score": float(hand_pair.score),
        "antipodal_mode": "triangle_face_pair",
        "antipodal_face_ids": np.asarray(face_pair.face_ids, dtype=np.int64),
        "antipodal_opposite_normal": float(face_pair.opposite_normal),
        "surface_triangles": np.asarray(face_pair.triangles, dtype=np.float32),
        "surface_contact_barycentric": np.asarray(result["surface_contact_barycentric"], dtype=np.float32),
        "surface_contact_coordinate_type": "triangle_barycentric",
        "surface_contact_local_points": np.asarray(result["surface_contact_local_points"], dtype=np.float32),
        "surface_contact_world_points": np.asarray(result["surface_contact_world_points"], dtype=np.float32),
        "target_contact_world_points": np.asarray(result["target_contact_world_points"], dtype=np.float32),
        "surface_contact_error": float(result["surface_contact_error"]),
        "surface_contact_error_per_point": np.asarray(result["surface_contact_error_per_point"], dtype=np.float32),
        "hand_object_normal_alignment": np.asarray(result["normal_alignment"], dtype=np.float32),
        "object_normals_world": np.asarray(result["object_normals_world"], dtype=np.float32),
        "optimization_loss": float(result["optimization_loss"]),
    }


def save_candidates(
    path: Path,
    records: list[dict],
    mesh: MeshData,
    obj_path: Path,
    joint_names: list[str],
    object_collision_info: dict,
    object_support_info: dict,
) -> None:
    payload = {
        "format": "fingereye.synthetic_top_grasp_candidates.v5.hand_object_barycentric_optimization_6dof_object_pose",
        "optimization_logic": (
            "URDF FK + cached holder triangle pairs + optimized hand/object triangle barycentric contacts "
            "+ object sx/sy/sz + full SO(3) rotation + xyz translation. "
            "Closed-form rotation includes a weighted point-distance Procrustes term plus antipodal normal alignment. "
            "Optimization uses relative min_z constraint min_hand_z - min_obj_z >= margin; "
            "min_obj_z and saved bottom normalization use CoACD/collision support vertices when available; "
            "contact sampling and normals use the visual mesh."
        ),
        "object_mesh_path": str(obj_path),
        "object_collision_info": object_collision_info,
        "object_support_info": object_support_info,
        "object_mesh_vertices_bounds": {"min": mesh.bounds_min.astype(np.float32), "max": mesh.bounds_max.astype(np.float32)},
        "hand_urdf": str(HAND_URDF),
        "fixed_hand_urdf": str(FIXED_HAND_URDF),
        "hand_root_link": str(args_cli.hand_root_link),
        "robot_root_pose_world": np.asarray(args_cli.robot_root_pose_env, dtype=np.float32),
        "robot_root_pose_env": np.asarray(args_cli.robot_root_pose_env, dtype=np.float32),
        "joint_names": list(joint_names),
        "control_joint_names": list(REPLAY_CONTROL_JOINT_NAMES),
        "seed_pkl": None if SEED_PKL is None else str(SEED_PKL),
        "seed_frame": int(args_cli.seed_frame),
        "seed_joint_order": str(args_cli.seed_joint_order),
        "source_full_joint_names": list(SOURCE_FULL_JOINT_NAMES),
        "hand_triangle_pair_pkl": None if HAND_TRIANGLE_PAIR_PKL is None else str(HAND_TRIANGLE_PAIR_PKL),
        "hand_triangle_pair_limit": int(args_cli.hand_triangle_pair_limit),
        "num_grasps": int(len(records)),
        "grasps": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f)
    summary = {
        "pkl": str(path),
        "num_grasps": int(len(records)),
        "best_score": float(records[0]["score"]) if records else float("nan"),
        "worst_saved_score": float(records[-1]["score"]) if records else float("nan"),
        "num_feasible": int(sum(1 for item in records if bool(item.get("feasible", False)))),
    }
    with path.with_suffix(".json").open("w") as f:
        json.dump(_jsonable(summary), f, indent=2)


def main() -> None:
    if int(args_cli.num_samples) < 1:
        raise ValueError("--num_samples must be >= 1")
    model = parse_robot_model(HAND_URDF)
    fixed_hand_model = parse_robot_model(FIXED_HAND_URDF)
    fixed_hand_joint_names = list(fixed_hand_model.movable_joints)
    q_map, q_values, joint_names, target_action = load_seed_q(model, SEED_PKL, int(args_cli.seed_frame))
    robot_root_pose = np.asarray(args_cli.robot_root_pose_env, dtype=np.float64).reshape(7)
    fk = forward_kinematics(model, q_map, robot_root_pose)
    mesh = load_mesh_data(OBJ_PATH)
    object_collision_info = _load_object_collision_info(OBJECT_COLLISION_MANIFEST, OBJ_PATH)
    object_support_vertices, object_support_info = _load_object_support_vertices(mesh, object_collision_info)
    print(
        f"[INFO] object support vertices for min_z: source={object_support_info['object_support_vertex_source']} "
        f"count={object_support_info['object_support_vertex_count']}",
        flush=True,
    )
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_root = Path(args_cli.output_dir).expanduser()
    if not out_root.is_absolute():
        out_root = out_root.resolve()
    sample_dir = out_root / f"{_sanitize_name(OBJ_PATH.stem)}_{timestamp}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    batch_summaries = []
    for sample_offset in range(int(args_cli.num_samples)):
        sample_idx = int(args_cli.sample_idx) + sample_offset
        surface_seed = int(args_cli.surface_seed) + sample_offset * int(args_cli.surface_seed_stride)
        print(f"[INFO] sample={sample_idx} seed={surface_seed}: loading holder triangle pairs from cache", flush=True)
        whole_hand_min_z = whole_hand_vertex_min_z(model, fk)
        index_triangles, thumb_triangles = prepare_holder_triangles(model, fk)
        if HAND_TRIANGLE_PAIR_PKL is None:
            raise ValueError("--hand_triangle_pair_pkl is required for triangle-barycentric synthesis.")
        hand_pairs = load_cached_triangle_hand_pairs(
            HAND_TRIANGLE_PAIR_PKL,
            SEED_PKL,
            index_triangles,
            thumb_triangles,
            whole_hand_min_z,
            int(args_cli.hand_triangle_pair_limit),
        )
        face_pairs = sample_antipodal_face_pairs(mesh, surface_seed + 307)
        print(
            f"[INFO] cached_triangle_hand_pairs={len(hand_pairs)} antipodal_face_pairs={len(face_pairs)} "
            f"whole_hand_min_z={whole_hand_min_z:.6g}",
            flush=True,
        )
        all_tasks = [(h, f) for h in hand_pairs for f in face_pairs]
        rng = np.random.default_rng(surface_seed + 409)
        max_tasks = max(1, min(len(all_tasks), int(args_cli.max_candidate_tasks)))
        tasks = [all_tasks[int(i)] for i in rng.choice(len(all_tasks), size=max_tasks, replace=False)] if max_tasks < len(all_tasks) else all_tasks
        raw_candidates = []
        started = time.time()
        base_pose = np.asarray(args_cli.object_pose_env, dtype=np.float64).reshape(7)
        optimization_batch_size = max(1, int(args_cli.optimization_batch_size))
        interval = max(1, int(args_cli.progress_interval))
        for batch_start in range(0, len(tasks), optimization_batch_size):
            batch_tasks = tasks[batch_start : batch_start + optimization_batch_size]
            batch_results = optimize_candidate_batch(
                mesh,
                object_support_vertices,
                batch_tasks,
                base_pose,
                surface_seed + 1009 + batch_start,
            )
            for (hand_pair, face_pair), result in zip(batch_tasks, batch_results, strict=True):
                raw_candidates.append({"hand_pair": hand_pair, "face_pair": face_pair, "result": result})
            task_idx = len(raw_candidates)
            if task_idx % interval == 0 or task_idx == len(tasks) or optimization_batch_size >= interval:
                elapsed = max(time.time() - started, 1.0e-6)
                feasible = sum(1 for item in raw_candidates if bool(item["result"]["feasible"]))
                print(
                    f"[INFO] optimization {task_idx}/{len(tasks)} feasible={feasible} "
                    f"batch={len(batch_tasks)} rate={task_idx / elapsed:.1f}/s",
                    flush=True,
                )
        raw_candidates.sort(key=candidate_sort_key)
        candidate_pool = raw_candidates
        if not bool(args_cli.save_infeasible_candidates):
            candidate_pool = [item for item in raw_candidates if bool(item["result"].get("feasible", False))]
            if not candidate_pool:
                print(
                    "[WARN] no feasible synthesized candidates; saving an empty candidate_top_grasps file. "
                    "Use --save_infeasible_candidates only for debugging rejected candidates.",
                    flush=True,
                )
        if int(args_cli.candidate_limit) > 0:
            keep_count = min(len(candidate_pool), int(args_cli.candidate_limit))
        else:
            keep_count = len(candidate_pool)
        records = [
            build_candidate_record(
                rank,
                item,
                model,
                q_values,
                target_action,
                OBJ_PATH,
                object_collision_info,
                joint_names,
                fixed_hand_joint_names,
                robot_root_pose,
                str(args_cli.hand_root_link),
            )
            for rank, item in enumerate(candidate_pool[:keep_count])
        ]
        candidate_path = sample_dir / ("candidate_top_grasps.pkl" if int(args_cli.num_samples) == 1 else f"candidate_top_grasps_{sample_idx}.pkl")
        save_candidates(candidate_path, records, mesh, OBJ_PATH, joint_names, object_collision_info, object_support_info)
        summary = {
            "sample_idx": int(sample_idx),
            "surface_seed": int(surface_seed),
            "candidate_top_grasps_pkl": str(candidate_path),
            "candidate_top_grasps_json": str(candidate_path.with_suffix(".json")),
            "num_hand_pairs": int(len(hand_pairs)),
            "hand_pair_source": str(HAND_TRIANGLE_PAIR_PKL),
            "hand_triangle_pair_limit": int(args_cli.hand_triangle_pair_limit),
            "hand_triangle_pool": int(args_cli.hand_triangle_pool),
            "num_antipodal_face_pairs": int(len(face_pairs)),
            "num_candidate_tasks": int(len(tasks)),
            "num_candidates_scored": int(len(raw_candidates)),
            "num_candidates_kept": int(len(records)),
            "num_feasible": int(sum(1 for item in records if bool(item.get("feasible", False)))),
            "best_score": float(records[0]["score"]) if records else float("nan"),
        }
        with (sample_dir / f"summary_{sample_idx}.json").open("w") as f:
            json.dump(_jsonable(summary), f, indent=2)
        batch_summaries.append(summary)
        print(json.dumps(_jsonable(summary), indent=2), flush=True)
    batch_summary = batch_summaries[0] if len(batch_summaries) == 1 else {"sample_dir": str(sample_dir), "num_samples": len(batch_summaries), "samples": batch_summaries}
    with (sample_dir / "summary.json").open("w") as f:
        json.dump(_jsonable(batch_summary), f, indent=2)
    print(json.dumps(_jsonable(batch_summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
