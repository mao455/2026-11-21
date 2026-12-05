#!/usr/bin/env python3
"""Plan hand-only cuRobo joint-space motions to synthesized grasp candidates."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pickle
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


DIR_PATH = Path(__file__).resolve().parents[1]
ASSET_DIR = DIR_PATH / "assets" / "xarm7_leap_right"
DEFAULT_ROBOT_CONFIG = ASSET_DIR / "leap_hand_only_curobo.yml"
DEFAULT_ROBOT_URDF = ASSET_DIR / "leap_hand_only.urdf"
DEFAULT_START_PKL = ASSET_DIR / "leap_hand_fixed_record_initial_pose.pkl"
DEFAULT_WORKER = DIR_PATH / "scripts" / "curobo_plan_worker.py"
BASE_JOINT_NAMES = ["base_x", "base_y", "base_z", "base_yaw", "base_pitch", "base_roll"]
TIGHT_HOLDER_LINKS = {"fingertip_holder", "thumb_holder"}


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "numpy._core":
            module = "numpy.core"
        elif module.startswith("numpy._core."):
            module = "numpy.core." + module.removeprefix("numpy._core.")
        return super().find_class(module, name)


def _pickle_load_compat(path: Path):
    with path.open("rb") as f:
        return _NumpyCompatUnpickler(f).load()


def _resolve_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    candidates = [Path.cwd() / p, DIR_PATH / p, DIR_PATH.parent / p]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name).strip("_") or "motion"


def _quat_matrix_wxyz(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    q = q / max(np.linalg.norm(q), 1.0e-12)
    w, x, y, z = q
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _parse_vec(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(item) for item in text.split()], dtype=np.float64)


def _translation_matrix(xyz: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return out


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64).reshape(3)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.asarray([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.asarray([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.asarray([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _origin_matrix(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    out = _translation_matrix(xyz)
    out[:3, :3] = _rpy_matrix(rpy)
    return out


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    axis = axis / max(np.linalg.norm(axis), 1.0e-12)
    x, y, z = axis
    c, s = math.cos(float(angle)), math.sin(float(angle))
    c1 = 1.0 - c
    rot = np.asarray(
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


def _yaw_pitch_roll_from_matrix(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    pitch = math.asin(float(np.clip(-rot[2, 0], -1.0, 1.0)))
    cp = math.cos(pitch)
    if abs(cp) > 1.0e-8:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(float(-rot[0, 1]), float(rot[1, 1]))
    return np.asarray([yaw, pitch, roll], dtype=np.float32)


def _quat_wxyz_from_matrix(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = np.asarray(
            [0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s],
            dtype=np.float64,
        )
    else:
        idx = int(np.argmax(np.diag(rot)))
        if idx == 0:
            s = math.sqrt(max(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2], 1.0e-12)) * 2.0
            quat = np.asarray(
                [(rot[2, 1] - rot[1, 2]) / s, 0.25 * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s],
                dtype=np.float64,
            )
        elif idx == 1:
            s = math.sqrt(max(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2], 1.0e-12)) * 2.0
            quat = np.asarray(
                [(rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s, 0.25 * s, (rot[1, 2] + rot[2, 1]) / s],
                dtype=np.float64,
            )
        else:
            s = math.sqrt(max(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1], 1.0e-12)) * 2.0
            quat = np.asarray(
                [(rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, 0.25 * s],
                dtype=np.float64,
            )
    return quat / max(np.linalg.norm(quat), 1.0e-12)


def _pose_matrix_wxyz(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64).reshape(7)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = _quat_matrix_wxyz(pose[3:7])
    out[:3, 3] = pose[:3]
    return out


def _pose_wxyz_from_matrix(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    return np.concatenate([transform[:3, 3], _quat_wxyz_from_matrix(transform[:3, :3])]).astype(np.float32)


def _box_vertices(size: np.ndarray) -> np.ndarray:
    half = np.asarray(size, dtype=np.float64).reshape(3) * 0.5
    return np.asarray(
        [[x, y, z] for x in (-half[0], half[0]) for y in (-half[1], half[1]) for z in (-half[2], half[2])],
        dtype=np.float64,
    )


def _geometry_vertices(geometry, urdf_dir: Path) -> np.ndarray | None:
    mesh_elem = geometry.find("mesh")
    if mesh_elem is not None and "filename" in mesh_elem.attrib:
        import trimesh

        mesh_path = Path(str(mesh_elem.attrib["filename"]))
        if not mesh_path.is_absolute():
            mesh_path = (urdf_dir / mesh_path).resolve()
        loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
        if not isinstance(loaded, trimesh.Trimesh):
            loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
        vertices = np.asarray(loaded.vertices, dtype=np.float64)
        scale = _parse_vec(mesh_elem.attrib.get("scale"), (1.0, 1.0, 1.0))
        return vertices * scale.reshape(1, 3)

    box_elem = geometry.find("box")
    if box_elem is not None and "size" in box_elem.attrib:
        return _box_vertices(_parse_vec(box_elem.attrib.get("size"), (0.0, 0.0, 0.0)))

    cylinder_elem = geometry.find("cylinder")
    if cylinder_elem is not None:
        import trimesh

        mesh = trimesh.creation.cylinder(
            radius=float(cylinder_elem.attrib["radius"]),
            height=float(cylinder_elem.attrib["length"]),
            sections=24,
        )
        return np.asarray(mesh.vertices, dtype=np.float64)

    sphere_elem = geometry.find("sphere")
    if sphere_elem is not None:
        import trimesh

        mesh = trimesh.creation.icosphere(radius=float(sphere_elem.attrib["radius"]), subdivisions=2)
        return np.asarray(mesh.vertices, dtype=np.float64)

    return None


def _load_urdf_fk_and_vertices(urdf_path: Path, geometry_mode: str):
    root = ET.parse(str(urdf_path)).getroot()
    children: dict[str, list[tuple[str, str, np.ndarray, np.ndarray, str]]] = {}
    parent_links = set()
    child_links = set()
    link_vertices: list[tuple[str, np.ndarray]] = []

    wanted_tags = ("collision", "visual") if geometry_mode == "both" else (geometry_mode,)
    for link in root.findall("link"):
        link_name = str(link.attrib["name"])
        for tag in wanted_tags:
            for elem in link.findall(tag):
                geometry = elem.find("geometry")
                if geometry is None:
                    continue
                vertices = _geometry_vertices(geometry, urdf_path.parent)
                if vertices is None or vertices.size == 0:
                    continue
                origin = elem.find("origin")
                xyz = _parse_vec(None if origin is None else origin.attrib.get("xyz"), (0.0, 0.0, 0.0))
                rpy = _parse_vec(None if origin is None else origin.attrib.get("rpy"), (0.0, 0.0, 0.0))
                tf = _origin_matrix(xyz, rpy)
                local_vertices = (tf[:3, :3] @ vertices.T).T + tf[:3, 3]
                link_vertices.append((link_name, local_vertices))

    for elem in root.findall("joint"):
        name = str(elem.attrib["name"])
        joint_type = str(elem.attrib.get("type", "fixed"))
        parent = elem.find("parent").attrib["link"]
        child = elem.find("child").attrib["link"]
        origin = elem.find("origin")
        xyz = _parse_vec(None if origin is None else origin.attrib.get("xyz"), (0.0, 0.0, 0.0))
        rpy = _parse_vec(None if origin is None else origin.attrib.get("rpy"), (0.0, 0.0, 0.0))
        axis_elem = elem.find("axis")
        axis = _parse_vec(None if axis_elem is None else axis_elem.attrib.get("xyz"), (1.0, 0.0, 0.0))
        children.setdefault(parent, []).append((name, joint_type, _origin_matrix(xyz, rpy), axis, child))
        parent_links.add(parent)
        child_links.add(child)

    roots = sorted(parent_links - child_links)
    root_link = roots[0] if roots else next(iter(parent_links))
    if not link_vertices:
        raise RuntimeError(f"No {geometry_mode} geometry vertices found in {urdf_path}")
    return root_link, children, link_vertices


def _joint_motion(joint_type: str, axis: np.ndarray, q: float) -> np.ndarray:
    if joint_type in ("revolute", "continuous"):
        return _axis_angle_matrix(axis, q)
    if joint_type == "prismatic":
        axis = axis / max(np.linalg.norm(axis), 1.0e-12)
        return _translation_matrix(axis * float(q))
    return np.eye(4, dtype=np.float64)


def _fk_transforms(root_link: str, children: dict, q_by_name: dict[str, float]) -> dict[str, np.ndarray]:
    transforms = {root_link: np.eye(4, dtype=np.float64)}
    stack = [root_link]
    while stack:
        parent = stack.pop()
        for name, joint_type, origin, axis, child in children.get(parent, []):
            transforms[child] = transforms[parent] @ origin @ _joint_motion(joint_type, axis, q_by_name.get(name, 0.0))
            stack.append(child)
    return transforms


def _exact_table_clearance(urdf_path: Path, q_path: np.ndarray, joint_names: list[str], geometry_mode: str) -> dict:
    root_link, children, link_vertices = _load_urdf_fk_and_vertices(urdf_path, geometry_mode)
    q_path = np.asarray(q_path, dtype=np.float32)
    min_z = float("inf")
    min_frame = -1
    min_link = ""
    for frame_idx, q_row in enumerate(q_path):
        q_by_name = {name: float(q_row[idx]) for idx, name in enumerate(joint_names) if idx < q_row.size}
        transforms = _fk_transforms(root_link, children, q_by_name)
        for link_name, vertices in link_vertices:
            if link_name not in transforms:
                continue
            tf = transforms[link_name]
            z_values = (tf[:3, :3] @ vertices.T).T[:, 2] + tf[:3, 3][2]
            item_min = float(np.min(z_values))
            if item_min < min_z:
                min_z = item_min
                min_frame = int(frame_idx)
                min_link = str(link_name)
    return {"min_z": float(min_z), "min_frame": int(min_frame), "min_link": min_link, "geometry_mode": str(geometry_mode)}


def _base_q_from_pose(pose_wxyz: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose_wxyz, dtype=np.float64).reshape(7)
    ypr = _yaw_pitch_roll_from_matrix(_quat_matrix_wxyz(pose[3:7]))
    return np.concatenate([pose[:3].astype(np.float32), ypr]).astype(np.float32)


def _direct_joint_origin(urdf_path: Path, parent_link: str, child_link: str) -> np.ndarray:
    root = ET.parse(str(urdf_path)).getroot()
    for elem in root.findall("joint"):
        parent = elem.find("parent")
        child = elem.find("child")
        if parent is None or child is None:
            continue
        if parent.attrib.get("link") != parent_link or child.attrib.get("link") != child_link:
            continue
        origin = elem.find("origin")
        xyz = _parse_vec(None if origin is None else origin.attrib.get("xyz"), (0.0, 0.0, 0.0))
        rpy = _parse_vec(None if origin is None else origin.attrib.get("rpy"), (0.0, 0.0, 0.0))
        return _origin_matrix(xyz, rpy)
    raise KeyError(f"No direct joint from {parent_link!r} to {child_link!r} in {urdf_path}")


def _normalize_hand_base_pose(payload: dict, robot_urdf: Path) -> dict:
    root_pose = payload.get("hand_root_pose_world", payload.get("hand_root_pose_env"))
    if root_pose is None:
        return payload
    root_pose = np.asarray(root_pose, dtype=np.float32).reshape(7)
    root_link = str(payload.get("hand_root_link", "palm_lower"))
    base_pose_raw = payload.get("hand_base_pose_world", payload.get("hand_base_pose_env"))
    base_pose = None if base_pose_raw is None else np.asarray(base_pose_raw, dtype=np.float32).reshape(7)
    base_is_missing_or_legacy = base_pose is None or np.allclose(base_pose, root_pose, atol=1.0e-6)
    if not base_is_missing_or_legacy or root_link == "base_hand":
        if base_pose is None:
            payload["hand_base_pose_world"] = root_pose
            payload["hand_base_pose_env"] = root_pose
            payload["hand_base_transform_world"] = _pose_matrix_wxyz(root_pose).astype(np.float32)
            payload["hand_base_transform_env"] = payload["hand_base_transform_world"]
        return payload

    try:
        base_to_root = _direct_joint_origin(robot_urdf, "base_hand", root_link)
    except KeyError:
        return payload
    base_transform = _pose_matrix_wxyz(root_pose) @ np.linalg.inv(base_to_root)
    base_pose = _pose_wxyz_from_matrix(base_transform)
    payload["hand_base_pose_world"] = base_pose
    payload["hand_base_pose_env"] = base_pose
    payload["hand_base_transform_world"] = base_transform.astype(np.float32)
    payload["hand_base_transform_env"] = base_transform.astype(np.float32)
    return payload


def _parse_cspace_joint_names(robot_config: Path) -> list[str]:
    lines = robot_config.read_text().splitlines()
    names: list[str] = []
    in_joint_names = False
    joint_indent = 0
    for line in lines:
        stripped = line.strip()
        if stripped == "joint_names:":
            in_joint_names = True
            joint_indent = len(line) - len(line.lstrip())
            continue
        if not in_joint_names:
            continue
        indent = len(line) - len(line.lstrip())
        if stripped.startswith("- "):
            names.append(stripped[2:].strip().strip("'\""))
            continue
        if stripped and indent <= joint_indent:
            break
    if not names:
        raise RuntimeError(f"Could not parse cspace joint_names from {robot_config}")
    return names


def _write_tight_holder_robot_config(
    robot_config: Path,
    output_dir: Path,
    holder_radius: float,
    position_limit_clip: float | None,
) -> Path:
    holder_radius = float(holder_radius)
    if holder_radius <= 0.0 and position_limit_clip is None:
        return robot_config
    radius_tag = f"{holder_radius:.4f}" if holder_radius > 0.0 else "keep"
    clip_tag = "keep" if position_limit_clip is None else f"{float(position_limit_clip):.4f}"
    output_path = output_dir / f"{robot_config.stem}_tight_holder_{radius_tag}_clip_{clip_tag}.yml"
    out_lines = []
    active_link: str | None = None
    active_indent = 0
    for line in robot_config.read_text().splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        section_name = stripped[:-1] if stripped.endswith(":") else ""
        if section_name in TIGHT_HOLDER_LINKS:
            active_link = section_name
            active_indent = indent
            out_lines.append(line)
            continue
        if active_link is not None and stripped and indent <= active_indent and not stripped.startswith("-"):
            active_link = None
        if position_limit_clip is not None and stripped.startswith("position_limit_clip:"):
            prefix = line[: line.index("position_limit_clip:")]
            out_lines.append(f"{prefix}position_limit_clip: {float(position_limit_clip):.6f}")
        elif active_link is not None and holder_radius > 0.0 and stripped.startswith("radius:"):
            prefix = line[: line.index("radius:")]
            out_lines.append(f"{prefix}radius: {holder_radius:.6f}")
        else:
            out_lines.append(line)
    output_path.write_text("\n".join(out_lines) + "\n")
    return output_path


def _hand_q_by_name(payload: dict) -> dict[str, float]:
    names = [str(name) for name in payload.get("joint_names", [])]
    q = np.asarray(payload.get("q", []), dtype=np.float32).reshape(-1)
    if not names or len(names) != q.size:
        raise ValueError("Hand pose payload must contain matching joint_names and q.")
    return {name: float(q[idx]) for idx, name in enumerate(names)}


def _pose_from_hand_payload(payload: dict) -> np.ndarray:
    pose = payload.get(
        "hand_base_pose_world",
        payload.get("hand_root_pose_world", payload.get("hand_base_pose_env", payload.get("hand_root_pose_env"))),
    )
    if pose is None:
        raise KeyError("Hand pose payload has no hand_base/root_pose_world/env.")
    return np.asarray(pose, dtype=np.float32).reshape(7)


def _compose_curobo_q(hand_pose_payload: dict, curobo_joint_names: list[str]) -> np.ndarray:
    base_q = _base_q_from_pose(_pose_from_hand_payload(hand_pose_payload))
    values = {name: float(base_q[idx]) for idx, name in enumerate(BASE_JOINT_NAMES)}
    # Candidate payloads keep the floating-base pose in hand_base_pose_* and may
    # leave q[base_*] at zero.  The pose is authoritative for base joints.
    values.update({name: value for name, value in _hand_q_by_name(hand_pose_payload).items() if name not in BASE_JOINT_NAMES})
    missing = [name for name in curobo_joint_names if name not in values]
    if missing:
        raise ValueError(f"Cannot compose cuRobo q; missing joints: {missing}")
    return np.asarray([values[name] for name in curobo_joint_names], dtype=np.float32)


def _load_start_payload(path: Path, robot_urdf: Path) -> dict:
    payload = _pickle_load_compat(path)
    out = {
        "format": str(payload.get("format", "fingereye.leap_hand_fixed_record_initial_pose.v1")),
        "robot_urdf": str(payload.get("robot_urdf", "")),
        "hand_root_link": str(payload.get("hand_root_link", "palm_lower")),
        "joint_names": [str(name) for name in payload["joint_names"]],
        "q": np.asarray(payload["q"], dtype=np.float32),
        "hand_root_pose_world": np.asarray(payload["hand_root_pose_world"], dtype=np.float32),
        "hand_root_pose_env": np.asarray(payload.get("hand_root_pose_env", payload["hand_root_pose_world"]), dtype=np.float32),
        "hand_root_transform_world": np.asarray(payload["hand_root_transform_world"], dtype=np.float32),
        "hand_root_transform_env": np.asarray(payload.get("hand_root_transform_env", payload["hand_root_transform_world"]), dtype=np.float32),
        "hand_base_pose_world": np.asarray(payload.get("hand_base_pose_world", payload["hand_root_pose_world"]), dtype=np.float32),
        "hand_base_pose_env": np.asarray(payload.get("hand_base_pose_env", payload.get("hand_root_pose_env", payload["hand_root_pose_world"])), dtype=np.float32),
        "hand_base_transform_world": np.asarray(payload.get("hand_base_transform_world", payload["hand_root_transform_world"]), dtype=np.float32),
        "hand_base_transform_env": np.asarray(payload.get("hand_base_transform_env", payload.get("hand_root_transform_env", payload["hand_root_transform_world"])), dtype=np.float32),
        "full_robot_root_pose_world": np.asarray(payload.get("full_robot_root_pose_world", []), dtype=np.float32),
    }
    return _normalize_hand_base_pose(out, robot_urdf)


def _candidate_hand_payload(grasp: dict, robot_urdf: Path) -> dict:
    cfg = dict(grasp.get("hand_pose_configuration", {}))
    if not cfg:
        raise KeyError("Candidate has no hand_pose_configuration.")
    out = {
        "format": str(cfg.get("format", "fingereye.leap_hand_fixed_candidate_pose.v1")),
        "robot_urdf": str(cfg.get("robot_urdf", grasp.get("hand_only_urdf", ""))),
        "full_robot_urdf": str(cfg.get("full_robot_urdf", "")),
        "hand_root_link": str(cfg.get("hand_root_link", grasp.get("hand_root_link", "palm_lower"))),
        "joint_names": [str(name) for name in cfg["joint_names"]],
        "q": np.asarray(cfg["q"], dtype=np.float32),
        "hand_root_pose_world": np.asarray(cfg["hand_root_pose_world"], dtype=np.float32),
        "hand_root_pose_env": np.asarray(cfg.get("hand_root_pose_env", cfg["hand_root_pose_world"]), dtype=np.float32),
        "hand_root_transform_world": np.asarray(cfg["hand_root_transform_world"], dtype=np.float32),
        "hand_root_transform_env": np.asarray(cfg.get("hand_root_transform_env", cfg["hand_root_transform_world"]), dtype=np.float32),
        "hand_base_pose_world": np.asarray(cfg.get("hand_base_pose_world", cfg["hand_root_pose_world"]), dtype=np.float32),
        "hand_base_pose_env": np.asarray(cfg.get("hand_base_pose_env", cfg.get("hand_root_pose_env", cfg["hand_root_pose_world"])), dtype=np.float32),
        "hand_base_transform_world": np.asarray(cfg.get("hand_base_transform_world", cfg["hand_root_transform_world"]), dtype=np.float32),
        "hand_base_transform_env": np.asarray(cfg.get("hand_base_transform_env", cfg.get("hand_root_transform_env", cfg["hand_root_transform_world"])), dtype=np.float32),
        "hand_root_z_lift": float(cfg.get("hand_root_z_lift", grasp.get("hand_root_z_lift", 0.0))),
    }
    return _normalize_hand_base_pose(out, robot_urdf)


def _world_cfg(include_table: bool, table_size: float, table_top_z: float = 0.0) -> dict:
    if not include_table:
        return {}
    table_thickness = 0.02
    return {
        "cuboid": {
            "table": {
                "dims": [float(table_size), float(table_size), table_thickness],
                "pose": [0.0, 0.0, float(table_top_z) - 0.5 * table_thickness, 1.0, 0.0, 0.0, 0.0],
            }
        }
    }


def _run_worker(worker: Path, request: dict, output_dir: Path, python_bin: str, keep_io: bool) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=str(output_dir), delete=False) as req_file:
        json.dump(request, req_file, indent=2)
        request_path = Path(req_file.name)
    result_path = request_path.with_name(request_path.stem + "_result.json")
    cmd = [python_bin, str(worker), "--request", str(request_path), "--output", str(result_path)]
    completed = subprocess.run(cmd, cwd=str(DIR_PATH.parent), text=True, capture_output=True)
    if completed.returncode != 0:
        error = completed.stderr.strip() or completed.stdout.strip() or f"worker exited {completed.returncode}"
        if not keep_io:
            request_path.unlink(missing_ok=True)
            result_path.unlink(missing_ok=True)
        raise RuntimeError(error)
    with result_path.open("r") as f:
        result = json.load(f)
    if not keep_io:
        request_path.unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)
    if not result.get("ok", False):
        raise RuntimeError(str(result.get("error", result)))
    return result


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan hand-only cuRobo motions to synthesized grasp candidates.")
    parser.add_argument("--candidate_pkl", required=True, help="Path to candidate_top_grasps.pkl.")
    parser.add_argument("--start_pkl", default=str(DEFAULT_START_PKL), help="Initial hand pose pkl from check_curobo_initial_pose.py.")
    parser.add_argument("--robot_config", default=str(DEFAULT_ROBOT_CONFIG), help="Hand-only cuRobo config with floating base.")
    parser.add_argument("--robot_urdf", default=str(DEFAULT_ROBOT_URDF), help="Hand-only URDF used for exact post-plan table checking.")
    parser.add_argument("--worker", default=str(DEFAULT_WORKER), help="curobo_plan_worker.py path.")
    parser.add_argument("--output_dir", default="", help="Output directory. Default: <candidate_dir>/motion_plans.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used to launch the cuRobo worker.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidate_limit", type=int, default=0)
    parser.add_argument("--feasible_only", action="store_true", default=False)
    parser.add_argument("--include_table", action="store_true", default=True, help="Include a z=0 table cuboid in cuRobo world.")
    parser.add_argument("--no_table", action="store_false", dest="include_table", help="Disable the z=0 cuRobo table cuboid.")
    parser.add_argument("--table_size", type=float, default=0.7)
    parser.add_argument("--self_collision_check", action="store_true", default=False)
    parser.add_argument("--relax_table_on_failure", action="store_true", default=False)
    parser.add_argument("--holder_sphere_radius", type=float, default=0.0005, help="Cap fingertip_holder/thumb_holder cuRobo sphere radius. <=0 keeps yaml unchanged.")
    parser.add_argument(
        "--position_limit_clip",
        type=float,
        default=0.0,
        help="Override cuRobo cspace position_limit_clip in the temporary planning config. Use -1 to keep the yaml value.",
    )
    parser.add_argument("--exact_table_check", action="store_true", default=True, help="Reject plans whose exact URDF geometry goes below z=0.")
    parser.add_argument("--no_exact_table_check", action="store_false", dest="exact_table_check", help="Disable exact post-plan table check.")
    parser.add_argument("--table_check_geometry", choices=("collision", "visual", "both"), default="both")
    parser.add_argument("--table_collision_tolerance", type=float, default=0.0, help="Allow min_z down to -tolerance during exact table check.")
    parser.add_argument(
        "--table_clearance_margin",
        type=float,
        default=0.002,
        help="Require exact URDF min_z to stay above this positive table clearance margin.",
    )
    parser.add_argument(
        "--curobo_table_clearance_margin",
        type=float,
        default=None,
        help=(
            "Height of the table top used inside cuRobo. "
            "Default matches --table_clearance_margin; use a smaller value when cuRobo's sphere model is too conservative."
        ),
    )
    parser.add_argument("--plan_attempts", type=int, default=8)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of candidate planning workers to run in parallel. Each worker is a separate cuRobo subprocess.",
    )
    parser.add_argument(
        "--planner_mode",
        choices=("auto", "batch", "worker"),
        default="auto",
        help=(
            "auto/batch uses cuRobo BatchMotionPlanner for all selected candidates in one GPU batch; "
            "worker keeps the previous per-candidate subprocess planner."
        ),
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=0,
        help="BatchMotionPlanner chunk size. Default 0 means all selected candidates in one batch.",
    )
    parser.add_argument(
        "--batch_success_ratio",
        type=float,
        default=1.0,
        help="Early-exit success ratio for BatchMotionPlanner.",
    )
    parser.add_argument(
        "--batch_prune_successes",
        action="store_true",
        default=True,
        help="In batch mode, retry only candidates that have not yet produced a saved valid plan.",
    )
    parser.add_argument(
        "--no_batch_prune_successes",
        action="store_false",
        dest="batch_prune_successes",
        help="Use one BatchMotionPlanner call with --plan_attempts for all candidates.",
    )
    parser.add_argument("--batch_warmup_iterations", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--interpolation_dt", type=float, default=0.01)
    parser.add_argument("--collision_activation_distance", type=float, default=0.0)
    parser.add_argument("--keep_worker_io", action="store_true", default=False)
    args = parser.parse_args()

    candidate_path = _resolve_path(args.candidate_pkl)
    start_path = _resolve_path(args.start_pkl)
    robot_config = _resolve_path(args.robot_config)
    robot_urdf = _resolve_path(args.robot_urdf)
    worker = _resolve_path(args.worker)
    output_dir = Path(args.output_dir).expanduser() if str(args.output_dir).strip() else candidate_path.parent / "motion_plans"
    if not output_dir.is_absolute():
        output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_payload = _pickle_load_compat(candidate_path)
    grasps = list(candidate_payload.get("grasps", []))
    if args.feasible_only:
        grasps = [grasp for grasp in grasps if bool(grasp.get("feasible", False))]
    if int(args.candidate_limit) > 0:
        grasps = grasps[: int(args.candidate_limit)]
    if not grasps:
        raise ValueError(f"No candidate grasps selected from {candidate_path}")

    position_limit_clip = None if float(args.position_limit_clip) < 0.0 else float(args.position_limit_clip)
    robot_config_for_planning = _write_tight_holder_robot_config(
        robot_config,
        output_dir,
        float(args.holder_sphere_radius),
        position_limit_clip,
    )
    if robot_config_for_planning != robot_config:
        print(f"[INFO] using tight-holder cuRobo config: {robot_config_for_planning}", flush=True)
    curobo_joint_names = _parse_cspace_joint_names(robot_config_for_planning)
    start_payload = _load_start_payload(start_path, robot_urdf)
    q_start = _compose_curobo_q(start_payload, curobo_joint_names)
    curobo_table_clearance_margin = (
        float(args.table_clearance_margin)
        if args.curobo_table_clearance_margin is None
        else float(args.curobo_table_clearance_margin)
    )
    world_cfg = _world_cfg(bool(args.include_table), float(args.table_size), curobo_table_clearance_margin)

    def _candidate_goal(local_idx_and_grasp: tuple[int, dict]) -> dict:
        local_idx, grasp = local_idx_and_grasp
        candidate_rank = int(grasp.get("candidate_rank", local_idx))
        source_clearance = grasp.get("holder_object_bottom_clearance", grasp.get("whole_hand_lowest_lifted_world"))
        if source_clearance is not None and float(source_clearance) < float(args.table_clearance_margin):
            return {
                "skip_summary": {
                    "candidate_rank": candidate_rank,
                    "ok": False,
                    "error": (
                        "source candidate table clearance is below requested margin: "
                        f"clearance={float(source_clearance):.6g}, margin={float(args.table_clearance_margin):.6g}. "
                        "Regenerate synthesized candidates with a larger --holder_object_bottom_margin."
                    ),
                    "source_holder_object_bottom_clearance": float(source_clearance),
                    "table_clearance_margin": float(args.table_clearance_margin),
                }
            }
        goal_payload = _candidate_hand_payload(grasp, robot_urdf)
        q_goal = _compose_curobo_q(goal_payload, curobo_joint_names)
        return {
            "local_idx": int(local_idx),
            "candidate_rank": candidate_rank,
            "grasp": grasp,
            "goal_payload": goal_payload,
            "q_goal": q_goal,
        }

    def _save_motion_plan(item: dict, q_path: np.ndarray, planner_info: dict) -> dict:
        candidate_rank = int(item["candidate_rank"])
        grasp = item["grasp"]
        goal_payload = item["goal_payload"]
        q_goal = np.asarray(item["q_goal"], dtype=np.float32)
        q_path = np.asarray(q_path, dtype=np.float32)
        out_path = output_dir / f"motion_plan_candidate_{candidate_rank:04d}.pkl"
        table_check = None
        if bool(args.exact_table_check):
            table_check = _exact_table_clearance(robot_urdf, q_path, curobo_joint_names, str(args.table_check_geometry))
            required_min_z = float(args.table_clearance_margin) - float(args.table_collision_tolerance)
            if float(table_check["min_z"]) < required_min_z:
                raise RuntimeError(
                    "exact table collision check failed: "
                    f"min_z={table_check['min_z']:.6g}, frame={table_check['min_frame']}, "
                    f"link={table_check['min_link']}, required_min_z={required_min_z:.6g}, "
                    f"clearance_margin={float(args.table_clearance_margin):.6g}, "
                    f"tolerance={float(args.table_collision_tolerance):.6g}"
                )
        motion_payload = {
            "format": "fingereye.synthetic_hand_motion_plan.v1",
            "candidate_pkl": str(candidate_path),
            "candidate_rank": candidate_rank,
            "source_candidate": grasp,
            "object_mesh_path": str(grasp.get("object_mesh_path", candidate_payload.get("object_mesh_path", ""))),
            "object_pose_world": np.asarray(grasp["object_pose_world"], dtype=np.float32),
            "object_pose_env": np.asarray(grasp.get("object_pose_env", grasp["object_pose_world"]), dtype=np.float32),
            "object_scale": np.asarray(grasp["object_scale"], dtype=np.float32),
            "robot_config": str(robot_config_for_planning),
            "source_robot_config": str(robot_config),
            "robot_urdf": str(robot_urdf),
            "joint_names": list(curobo_joint_names),
            "q_start": q_start.astype(np.float32),
            "q_goal": q_goal.astype(np.float32),
            "planned_q_path": q_path,
            "q_path": q_path,
            "start_hand_pose_configuration": start_payload,
            "goal_hand_pose_configuration": goal_payload,
            "planner_info": planner_info,
            "exact_table_check": table_check,
            "table_clearance_margin": float(args.table_clearance_margin),
            "curobo_table_clearance_margin": float(curobo_table_clearance_margin),
            "world_cfg": world_cfg,
            "planning_ok": True,
        }
        with out_path.open("wb") as f:
            pickle.dump(motion_payload, f)
        return {
            "candidate_rank": candidate_rank,
            "ok": True,
            "motion_pkl": str(out_path),
            "num_waypoints": int(q_path.shape[0]),
            "planned_to_final_grasp": bool(planner_info.get("planned_to_final_grasp", False)),
            "exact_table_min_z": None if table_check is None else float(table_check["min_z"]),
            "table_clearance_margin": float(args.table_clearance_margin),
            "curobo_table_clearance_margin": float(curobo_table_clearance_margin),
        }

    def plan_one(local_idx_and_grasp: tuple[int, dict]) -> dict:
        item = _candidate_goal(local_idx_and_grasp)
        if "skip_summary" in item:
            summary = item["skip_summary"]
            print(f"[WARN] planning skipped candidate_rank={summary['candidate_rank']}: {summary['error']}", flush=True)
            return summary
        candidate_rank = int(item["candidate_rank"])
        q_goal = np.asarray(item["q_goal"], dtype=np.float32)
        request = {
            "robot_config": str(robot_config_for_planning),
            "world_cfg": world_cfg,
            "joint_names": curobo_joint_names,
            "q_start": q_start.tolist(),
            "q_goal": q_goal.tolist(),
            "device": str(args.device),
            "plan_attempts": int(args.plan_attempts),
            "timeout": float(args.timeout),
            "interpolation_dt": float(args.interpolation_dt),
            "collision_activation_distance": float(args.collision_activation_distance),
            "self_collision_check": bool(args.self_collision_check),
            "relax_object_collision_on_failure": False,
            "relax_table_collision_on_failure": bool(args.relax_table_on_failure),
            "relax_self_collision_on_failure": bool(args.self_collision_check),
        }
        out_path = output_dir / f"motion_plan_candidate_{candidate_rank:04d}.pkl"
        print(f"[INFO] planning candidate_rank={candidate_rank} -> {out_path}", flush=True)
        try:
            result = _run_worker(worker, request, output_dir, str(args.python), bool(args.keep_worker_io))
            q_path = np.asarray(result["q_path"], dtype=np.float32)
            return _save_motion_plan(item, q_path, result.get("info", {}))
        except Exception as exc:
            print(f"[WARN] planning failed candidate_rank={candidate_rank}: {exc}", flush=True)
            return {"candidate_rank": candidate_rank, "ok": False, "error": str(exc)}

    def _joint_state_batch(position: np.ndarray, joint_names: list[str], device_cfg):
        import torch

        try:
            from curobo.types import JointState
        except Exception:
            try:
                from curobo.types.robot import JointState
            except Exception:
                from curobo.types.state import JointState

        device = getattr(device_cfg, "device", torch.device(str(args.device)))
        pos = torch.as_tensor(np.asarray(position, dtype=np.float32), device=device)
        if pos.ndim != 2:
            pos = pos.reshape(pos.shape[0], -1)
        try:
            return JointState.from_position(pos, joint_names=joint_names)
        except TypeError:
            return JointState(position=pos, joint_names=joint_names)

    def _first_success_seed(success_arr: np.ndarray, batch_index: int) -> tuple[bool, int]:
        arr = np.asarray(success_arr)
        if arr.ndim == 0:
            return bool(arr.item()), 0
        if arr.ndim == 1:
            return bool(arr[batch_index]), 0
        row = np.asarray(arr[batch_index]).reshape(-1)
        good = np.nonzero(row.astype(bool))[0]
        if good.size == 0:
            return False, 0
        return True, int(good[0])

    def _batch_result_paths(result, robot_joint_names: list[str], request_joint_names: list[str], batch_count: int):
        import torch
        from curobo_plan_worker import _reorder_path

        if result is None:
            return [None] * batch_count, np.zeros((batch_count,), dtype=bool), {}
        success = getattr(result, "success", False)
        success_arr = success.detach().cpu().numpy() if torch.is_tensor(success) else np.asarray(success)
        traj = getattr(result, "interpolated_trajectory", None)
        if traj is None:
            traj = getattr(result, "js_solution", None)
        if traj is None:
            return [None] * batch_count, np.zeros((batch_count,), dtype=bool), {"success_shape": list(np.asarray(success_arr).shape)}
        if hasattr(traj, "get_ordered_joint_state"):
            traj = traj.get_ordered_joint_state(robot_joint_names)
        position = getattr(traj, "position", traj)
        arr = position.detach().cpu().numpy() if torch.is_tensor(position) else np.asarray(position)
        arr = np.asarray(arr, dtype=np.float32)
        last_tstep = getattr(result, "interpolated_last_tstep", None)
        last_arr = last_tstep.detach().cpu().numpy() if torch.is_tensor(last_tstep) else (
            None if last_tstep is None else np.asarray(last_tstep)
        )

        paths = []
        ok_flags = []
        seed_indices = []
        for batch_index in range(batch_count):
            ok, seed_index = _first_success_seed(success_arr, batch_index)
            ok_flags.append(ok)
            seed_indices.append(seed_index)
            if not ok:
                paths.append(None)
                continue
            if arr.ndim == 4:
                path = arr[batch_index, seed_index]
            elif arr.ndim == 3:
                path = arr[batch_index]
            elif arr.ndim == 2 and batch_count == 1:
                path = arr
            else:
                raise RuntimeError(f"Unexpected BatchMotionPlanner trajectory shape: {arr.shape}")
            if last_arr is not None:
                if np.asarray(last_arr).ndim == 2:
                    end = int(last_arr[batch_index, seed_index]) + 1
                elif np.asarray(last_arr).ndim == 1:
                    end = int(last_arr[batch_index]) + 1
                else:
                    end = int(np.asarray(last_arr).reshape(-1)[0]) + 1
                if end > 1:
                    path = path[:end]
            paths.append(_reorder_path(path, robot_joint_names, request_joint_names))
        debug = {
            "success_shape": list(np.asarray(success_arr).shape),
            "trajectory_shape": list(arr.shape),
            "success": [bool(v) for v in ok_flags],
            "success_seed_index": [int(v) for v in seed_indices],
        }
        return paths, np.asarray(ok_flags, dtype=bool), debug

    def plan_batch(indexed_grasps: list[tuple[int, dict]]) -> list[dict]:
        import torch
        from curobo_plan_worker import (
            _activate_curobo_paths,
            _reorder_vector,
            _robot_joint_names,
            _scene_cfg_or_none,
        )

        _activate_curobo_paths()
        from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg

        device = torch.device(str(args.device))
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(f"BatchMotionPlanner requires CUDA, got device={device}, cuda_available={torch.cuda.is_available()}.")

        prepared = []
        summaries = []
        for entry in indexed_grasps:
            item = _candidate_goal(entry)
            if "skip_summary" in item:
                summary = item["skip_summary"]
                print(f"[WARN] planning skipped candidate_rank={summary['candidate_rank']}: {summary['error']}", flush=True)
                summaries.append(summary)
            else:
                prepared.append(item)
        if not prepared:
            return sorted(summaries, key=lambda item: int(item.get("candidate_rank", 10**9)))

        chunk_size = int(args.batch_size) if int(args.batch_size) > 0 else len(prepared)
        chunk_size = max(1, min(chunk_size, len(prepared)))
        print(
            f"[INFO] planning with cuRobo BatchMotionPlanner: candidates={len(prepared)} chunk_size={chunk_size}",
            flush=True,
        )
        scene_cfg, collision_cache = _scene_cfg_or_none(world_cfg)
        request_joint_names = list(curobo_joint_names)
        for chunk_start in range(0, len(prepared), chunk_size):
            chunk = prepared[chunk_start : chunk_start + chunk_size]
            batch_count = len(chunk)
            started_batch = time.time()
            print(f"[INFO] batch planning candidates {chunk_start}-{chunk_start + batch_count - 1} (B={batch_count})", flush=True)
            device_cfg = DeviceCfg(device=device, dtype=torch.float32)
            motion_cfg = MotionPlannerCfg.create(
                robot=str(robot_config_for_planning),
                scene_model=scene_cfg,
                collision_cache=collision_cache,
                device_cfg=device_cfg,
                optimizer_collision_activation_distance=float(args.collision_activation_distance),
                self_collision_check=bool(args.self_collision_check),
                max_batch_size=batch_count,
            )
            planner = BatchMotionPlanner(motion_cfg)
            try:
                warmup_iters = max(0, int(args.batch_warmup_iterations))
                if warmup_iters > 0 and hasattr(planner, "warmup"):
                    planner.warmup(enable_graph=False, num_warmup_iterations=warmup_iters)
                robot_joint_names = list(getattr(planner, "joint_names", [])) or _robot_joint_names(str(robot_config_for_planning))
                q_start_robot = _reorder_vector(q_start, request_joint_names, robot_joint_names)
                has_virtual_base = any(name.startswith("base_") for name in robot_joint_names[:6])
                max_attempts = max(1, int(args.plan_attempts))

                def run_batch_once(active_chunk: list[dict], max_attempts_this_call: int):
                    active_count = len(active_chunk)
                    padded_chunk = list(active_chunk)
                    if active_count < batch_count:
                        padded_chunk.extend([active_chunk[-1]] * (batch_count - active_count))
                    padded_count = len(padded_chunk)
                    q_goals_robot = np.stack(
                        [
                            _reorder_vector(np.asarray(item["q_goal"], dtype=np.float32), request_joint_names, robot_joint_names)
                            for item in padded_chunk
                        ],
                        axis=0,
                    )
                    q_starts_robot = np.repeat(q_start_robot.reshape(1, -1), padded_count, axis=0)
                    start_state = _joint_state_batch(q_starts_robot, robot_joint_names, device_cfg)
                    goal_state = _joint_state_batch(q_goals_robot, robot_joint_names, device_cfg)
                    enable_graph_attempt = max_attempts_this_call + 1 if has_virtual_base else 1
                    result = planner.plan_cspace(
                        goal_states=goal_state,
                        current_state=start_state,
                        max_attempts=max_attempts_this_call,
                        success_ratio=float(args.batch_success_ratio),
                        enable_graph_attempt=enable_graph_attempt,
                    )
                    paths, ok_flags, debug = _batch_result_paths(result, robot_joint_names, request_joint_names, padded_count)
                    debug["active_batch_size"] = int(active_count)
                    debug["padded_batch_size"] = int(padded_count)
                    debug["planner_batch_size"] = int(batch_count)
                    return paths, ok_flags, debug

                if bool(args.batch_prune_successes):
                    remaining = list(chunk)
                    attempts_used: dict[int, int] = {int(item["candidate_rank"]): 0 for item in chunk}
                    last_debug: dict[int, dict] = {}
                    last_error: dict[int, str] = {}
                    for attempt_idx in range(max_attempts):
                        if not remaining:
                            break
                        attempt_started = time.time()
                        print(
                            f"[INFO] batch planning attempt {attempt_idx + 1}/{max_attempts}: "
                            f"remaining={len(remaining)}",
                            flush=True,
                        )
                        paths, ok_flags, debug = run_batch_once(remaining, 1)
                        elapsed_attempt = float(time.time() - attempt_started)
                        next_remaining = []
                        for local_batch_idx, item in enumerate(remaining):
                            candidate_rank = int(item["candidate_rank"])
                            attempts_used[candidate_rank] = attempt_idx + 1
                            last_debug[candidate_rank] = debug
                            if not bool(ok_flags[local_batch_idx]) or paths[local_batch_idx] is None:
                                last_error[candidate_rank] = "cuRobo BatchMotionPlanner failed this candidate."
                                next_remaining.append(item)
                                continue
                            planner_info = {
                                "curobo_backend": "batch_motion_planner_prune_successes",
                                "batch_planning_time_s": float(time.time() - started_batch),
                                "batch_attempt_time_s": elapsed_attempt,
                                "batch_size": batch_count,
                                "active_batch_size": len(remaining),
                                "batch_index": local_batch_idx,
                                "batch_attempt_round": attempt_idx + 1,
                                "candidate_attempts_used": attempt_idx + 1,
                                "worker_input_joint_order": "isaac",
                                "worker_planner_joint_order": robot_joint_names,
                                "world_collision_cache": collision_cache or {},
                                "planned_goal_fraction": 1.0,
                                "planned_to_final_grasp": True,
                                "batch_debug": debug,
                            }
                            try:
                                summaries.append(_save_motion_plan(item, paths[local_batch_idx], planner_info))
                                last_error.pop(candidate_rank, None)
                            except Exception as exc:
                                last_error[candidate_rank] = str(exc)
                                print(
                                    f"[WARN] batch post-check failed candidate_rank={candidate_rank} "
                                    f"at attempt={attempt_idx + 1}: {exc}",
                                    flush=True,
                                )
                                next_remaining.append(item)
                        print(
                            f"[INFO] batch attempt {attempt_idx + 1}/{max_attempts} done: "
                            f"saved={len(remaining) - len(next_remaining)}, still_remaining={len(next_remaining)}, "
                            f"elapsed={elapsed_attempt:.3f}s",
                            flush=True,
                        )
                        remaining = next_remaining
                    for item in remaining:
                        candidate_rank = int(item["candidate_rank"])
                        summary = {
                            "candidate_rank": candidate_rank,
                            "ok": False,
                            "error": last_error.get(candidate_rank, "cuRobo BatchMotionPlanner failed this candidate."),
                            "candidate_attempts_used": int(attempts_used.get(candidate_rank, max_attempts)),
                            "batch_debug": last_debug.get(candidate_rank, {}),
                        }
                        print(
                            f"[WARN] batch planning failed candidate_rank={candidate_rank} "
                            f"after attempts={summary['candidate_attempts_used']}: {summary['error']}",
                            flush=True,
                        )
                        summaries.append(summary)
                else:
                    paths, ok_flags, debug = run_batch_once(chunk, max_attempts)
                    elapsed_batch = float(time.time() - started_batch)
                    for local_batch_idx, item in enumerate(chunk):
                        candidate_rank = int(item["candidate_rank"])
                        if not bool(ok_flags[local_batch_idx]) or paths[local_batch_idx] is None:
                            summary = {
                                "candidate_rank": candidate_rank,
                                "ok": False,
                                "error": "cuRobo BatchMotionPlanner failed this candidate.",
                                "batch_debug": debug,
                            }
                            print(f"[WARN] batch planning failed candidate_rank={candidate_rank}", flush=True)
                            summaries.append(summary)
                            continue
                        planner_info = {
                            "curobo_backend": "batch_motion_planner",
                            "batch_planning_time_s": elapsed_batch,
                            "batch_size": batch_count,
                            "batch_index": local_batch_idx,
                            "candidate_attempts_used": max_attempts,
                            "worker_input_joint_order": "isaac",
                            "worker_planner_joint_order": robot_joint_names,
                            "world_collision_cache": collision_cache or {},
                            "planned_goal_fraction": 1.0,
                            "planned_to_final_grasp": True,
                            "batch_debug": debug,
                        }
                        try:
                            summaries.append(_save_motion_plan(item, paths[local_batch_idx], planner_info))
                        except Exception as exc:
                            print(f"[WARN] batch post-check failed candidate_rank={candidate_rank}: {exc}", flush=True)
                            summaries.append({"candidate_rank": candidate_rank, "ok": False, "error": str(exc)})
            finally:
                try:
                    planner.destroy()
                except Exception:
                    pass
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return sorted(summaries, key=lambda item: int(item.get("candidate_rank", 10**9)))

    summaries = []
    started_all = time.time()
    indexed_grasps = list(enumerate(grasps))
    planner_mode_used = str(args.planner_mode)
    if str(args.planner_mode) in ("auto", "batch"):
        try:
            summaries = plan_batch(indexed_grasps)
            planner_mode_used = "batch"
        except Exception as exc:
            if str(args.planner_mode) == "batch":
                raise
            print(f"[WARN] BatchMotionPlanner unavailable or failed before producing summaries; falling back to workers: {exc}", flush=True)
            summaries = []
            planner_mode_used = "worker_fallback"
    if not summaries and planner_mode_used != "batch":
        num_workers = max(1, int(args.num_workers))
        if num_workers == 1:
            summaries = [plan_one(item) for item in indexed_grasps]
        else:
            print(f"[INFO] planning in parallel with num_workers={num_workers}", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
                future_to_idx = {executor.submit(plan_one, item): item[0] for item in indexed_grasps}
                for future in concurrent.futures.as_completed(future_to_idx):
                    summaries.append(future.result())
            summaries = sorted(summaries, key=lambda item: int(item.get("candidate_rank", 10**9)))

    summary_payload = {
        "candidate_pkl": str(candidate_path),
        "start_pkl": str(start_path),
        "robot_config": str(robot_config_for_planning),
        "source_robot_config": str(robot_config),
        "robot_urdf": str(robot_urdf),
        "output_dir": str(output_dir),
        "table_clearance_margin": float(args.table_clearance_margin),
        "curobo_table_clearance_margin": float(curobo_table_clearance_margin),
        "num_candidates": int(len(grasps)),
        "num_success": int(sum(1 for item in summaries if bool(item.get("ok", False)))),
        "planner_mode": planner_mode_used,
        "batch_prune_successes": bool(args.batch_prune_successes) if planner_mode_used == "batch" else False,
        "elapsed_s": float(time.time() - started_all),
        "plans": summaries,
    }
    summary_path = output_dir / "motion_plan_summary.json"
    with summary_path.open("w") as f:
        json.dump(_jsonable(summary_payload), f, indent=2)
    print(json.dumps(_jsonable(summary_payload), indent=2), flush=True)


if __name__ == "__main__":
    main()
