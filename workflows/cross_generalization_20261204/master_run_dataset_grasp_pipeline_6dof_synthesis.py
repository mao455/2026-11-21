#!/usr/bin/env python3
"""Run 6DoF-object-pose synthesis -> motion planning -> rollout for many objects/seeds.

This is a dataset-level orchestrator.  It keeps the existing stage scripts
standalone and calls them as subprocesses:

1. synthesize_final_grasp_6dof_obj_pose.py
2. run_synth_grasp_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import select
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path


FILE_PATH = Path(__file__).resolve()
SCRIPT_DIR = FILE_PATH.parent
DIR_PATH = SCRIPT_DIR.parent
REPO_DIR = DIR_PATH.parent
SYNTH_SCRIPT = SCRIPT_DIR / "synthesize_final_grasp_6dof_obj_pose.py"
PIPELINE_SCRIPT = SCRIPT_DIR / "run_synth_grasp_pipeline.py"


OBJ_SUFFIXES = {".obj", ".stl", ".usd", ".usda", ".usdc"}
SEED_SUFFIXES = {".pkl"}


def _resolve_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    candidates = [Path.cwd() / p, DIR_PATH / p, REPO_DIR / p]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _sanitize_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return clean or "item"


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _collect_files(root: Path, suffixes: set[str], recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    files = [p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in suffixes]
    return sorted(files, key=lambda p: str(p.relative_to(root)))


def _make_pairs(objects: list[Path], seeds: list[Path], mode: str) -> list[tuple[Path, Path]]:
    mode = str(mode).lower()
    if mode == "product":
        return [(obj, seed) for obj in objects for seed in seeds]
    if mode == "zip":
        n = min(len(objects), len(seeds))
        return list(zip(objects[:n], seeds[:n], strict=False))
    if mode == "name":
        by_stem = {seed.stem: seed for seed in seeds}
        pairs = [(obj, by_stem[obj.stem]) for obj in objects if obj.stem in by_stem]
        if not pairs:
            raise RuntimeError("No same-stem object/seed pairs found with --pairing name.")
        return pairs
    raise ValueError(f"Unknown pairing mode: {mode}")


def _terminate_process_group(proc: subprocess.Popen, log, grace_seconds: float = 10.0) -> int:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except Exception as exc:
        log.write(f"\n[WATCHDOG] failed to send SIGTERM to process group {proc.pid}: {exc}\n")
        try:
            proc.terminate()
        except Exception:
            pass

    deadline = time.time() + float(grace_seconds)
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.2)

    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception as exc:
            log.write(f"\n[WATCHDOG] failed to send SIGKILL to process group {proc.pid}: {exc}\n")
            try:
                proc.kill()
            except Exception:
                pass
    return int(proc.wait())


def _run_command(name: str, cmd: list[str], log_path: Path, inactivity_timeout: float = 300.0) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[DATASET] start {name}", flush=True)
    print("[DATASET] " + " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("w") as log:
        log.write("[CMD] " + " ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,
            start_new_session=True,
        )
        assert proc.stdout is not None
        last_output_time = time.time()
        timed_out = False
        timeout_reason = None
        while True:
            ready, _, _ = select.select([proc.stdout], [], [], 1.0)
            if ready:
                line = proc.stdout.readline()
                if line:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    last_output_time = time.time()

            returncode = proc.poll()
            if returncode is not None:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                break

            if float(inactivity_timeout) > 0.0 and time.time() - last_output_time > float(inactivity_timeout):
                timed_out = True
                timeout_reason = (
                    f"{name} emitted no output for {float(inactivity_timeout):.1f}s; "
                    "killing process group"
                )
                print(f"[DATASET][WATCHDOG] {timeout_reason}", flush=True)
                log.write(f"\n[WATCHDOG] {timeout_reason}\n")
                log.flush()
                returncode = _terminate_process_group(proc, log)
                break
    elapsed = time.time() - started
    result = {
        "name": name,
        "cmd": cmd,
        "log_path": str(log_path),
        "returncode": int(returncode),
        "ok": bool(returncode == 0),
        "elapsed_wall_time": float(elapsed),
        "timed_out": bool(timed_out),
        "inactivity_timeout": float(inactivity_timeout),
        "timeout_reason": timeout_reason,
    }
    if timed_out:
        raise RuntimeError(f"{name} timed out after {inactivity_timeout:.1f}s without output. See log: {log_path}")
    if returncode != 0:
        raise RuntimeError(f"{name} failed with return code {returncode}. See log: {log_path}")
    print(f"[DATASET] done {name}: {elapsed:.1f}s", flush=True)
    return result


def _read_json(path: Path) -> dict:
    with path.open("r") as f:
        return json.load(f)


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "numpy._core":
            module = "numpy.core"
        elif module.startswith("numpy._core."):
            module = "numpy.core." + module.removeprefix("numpy._core.")
        return super().find_class(module, name)


def _read_candidate_count(path: Path) -> int:
    with path.open("rb") as f:
        payload = _NumpyCompatUnpickler(f).load()
    return int(len(payload.get("grasps", [])))


def _job_key(obj_path: Path | str, seed_pkl: Path | str) -> tuple[str, str]:
    return (str(_resolve_path(obj_path)), str(_resolve_path(seed_pkl)))


def _load_job_key_file(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    data = _read_json(path)
    items = data.get("jobs", data if isinstance(data, list) else [])
    keys = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        obj = item.get("object_path")
        seed = item.get("seed_pkl")
        if obj and seed:
            keys.add(_job_key(obj, seed))
    return keys


def _quality_summary_from_candidate_dir(candidate_dir: Path, z_drop_threshold: float) -> dict:
    rollouts = []
    summary_paths = [
        candidate_dir / "whole_pipeline" / "summary.json",
        candidate_dir / "gravity_check" / "summary.json",
    ]
    for path in summary_paths:
        if not path.exists():
            continue
        try:
            data = _read_json(path)
        except Exception:
            continue
        for item in data.get("rollouts", []):
            if not isinstance(item, dict) or item.get("object_z_drop") is None:
                continue
            try:
                z_drop = float(item["object_z_drop"])
            except Exception:
                continue
            if not math.isfinite(z_drop):
                continue
            rank = item.get("candidate_rank")
            if rank is None:
                source = str(item.get("rollout_pkl", item.get("source_motion_plan_pkl", "")))
                digits = "".join(ch for ch in Path(source).stem.split("_")[-1] if ch.isdigit())
                rank = int(digits) if digits else None
            rollouts.append(
                {
                    "candidate_rank": rank,
                    "object_z_drop": z_drop,
                    "rollout_pkl": item.get("rollout_pkl"),
                    "video_path": item.get("video_path"),
                    "video_selected_for_job": bool(item.get("video_selected_for_job", False)),
                }
            )
    rollouts = sorted(rollouts, key=lambda item: float(item["object_z_drop"]))
    below = [item for item in rollouts if float(item["object_z_drop"]) < float(z_drop_threshold)]
    return {
        "z_drop_threshold": float(z_drop_threshold),
        "num_candidates_with_z_drop": int(len(rollouts)),
        "num_candidates_below_threshold": int(len(below)),
        "best_candidate_rank": rollouts[0].get("candidate_rank") if rollouts else None,
        "best_object_z_drop": float(rollouts[0]["object_z_drop"]) if rollouts else None,
        "bad_no_candidate_below_threshold": bool(len(below) == 0),
        "rollouts": rollouts,
    }


def _write_bad_jobs_file(path: Path, records: dict[tuple[str, str], dict], output_root: Path, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = sorted(records.values(), key=lambda item: (str(item.get("object_path", "")), str(item.get("seed_pkl", ""))))
    with path.open("w") as f:
        json.dump(
            _jsonable(
                {
                    "format": "fingereye.dataset_bad_quality_skip_list.v1",
                    "description": "Jobs where no candidate has object_z_drop below the configured threshold.",
                    "output_root": str(output_root),
                    "z_drop_threshold": float(threshold),
                    "num_jobs": int(len(jobs)),
                    "jobs": jobs,
                }
            ),
            f,
            indent=2,
        )


def _find_candidate_from_synth_output(synth_output_root: Path, obj_path: Path, started_at: float) -> Path:
    prefix = _sanitize_name(obj_path.stem) + "_"
    dirs = [
        p
        for p in synth_output_root.iterdir()
        if p.is_dir() and p.name.startswith(prefix) and p.stat().st_mtime >= started_at - 2.0
    ]
    if not dirs:
        # Fallback to newest matching directory.
        dirs = [p for p in synth_output_root.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not dirs:
        raise FileNotFoundError(f"Could not find synth output directory for {obj_path} under {synth_output_root}")
    sample_dir = max(dirs, key=lambda p: p.stat().st_mtime)
    summary_path = sample_dir / "summary.json"
    if summary_path.exists():
        summary = _read_json(summary_path)
        if "candidate_top_grasps_pkl" in summary:
            candidate = Path(summary["candidate_top_grasps_pkl"])
            return candidate if candidate.is_absolute() else (REPO_DIR / candidate).resolve()
        samples = summary.get("samples")
        if isinstance(samples, list) and samples and "candidate_top_grasps_pkl" in samples[0]:
            candidate = Path(samples[0]["candidate_top_grasps_pkl"])
            return candidate if candidate.is_absolute() else (REPO_DIR / candidate).resolve()
    candidates = sorted(sample_dir.glob("candidate_top_grasps*.pkl"))
    if not candidates:
        raise FileNotFoundError(f"No candidate_top_grasps*.pkl found in {sample_dir}")
    return candidates[0].resolve()


def _add_scalar(cmd: list[str], flag: str, value) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run dataset pipeline with synthesize_final_grasp_6dof_obj_pose.py as the synthesis stage."
    )
    parser.add_argument("--obj_dir", required=True, help="Folder containing object meshes.")
    parser.add_argument("--joint_dir", required=True, help="Folder containing seed hand joint pkl files.")
    parser.add_argument("--output_root", default=str(DIR_PATH / "outputs" / "synth_grasp_dataset"))
    parser.add_argument("--pairing", choices=("product", "zip", "name"), default="product")
    parser.add_argument("--recursive", action="store_true", default=False)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--save_video", action="store_true", default=True, help="Save rollout/gravity mp4 videos.")
    parser.add_argument("--no_video", action="store_false", dest="save_video", help="Disable all rollout/gravity video capture and mp4 writing.")
    parser.add_argument(
        "--video_policy",
        choices=("best_z_drop", "all"),
        default="best_z_drop",
        help="When videos are enabled, save only the lowest object_z_drop candidate by default.",
    )
    parser.add_argument("--job_limit", type=int, default=0)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip jobs already marked ok in dataset_pipeline_summary.json.",
    )
    parser.add_argument("--stop_on_failure", action="store_true", default=False)
    parser.add_argument(
        "--stage_inactivity_timeout",
        type=float,
        default=300.0,
        help="Kill a synth/pipeline stage if it emits no output for this many seconds. Use <=0 to disable.",
    )

    parser.add_argument("--synth_candidate_limit", type=int, default=0)
    parser.add_argument("--pipeline_candidate_limit", type=int, default=30)
    parser.add_argument("--optimization_batch_size", type=int, default=1000)
    parser.add_argument("--max_candidate_tasks", type=int, default=4096)
    parser.add_argument("--opt_steps", type=int, default=100)
    parser.add_argument("--opt_lr", type=float, default=0.05)
    parser.add_argument("--surface_contact_tolerance", type=float, default=0.003)
    parser.add_argument("--holder_object_bottom_margin", type=float, default=0.002)
    parser.add_argument("--seed_frame", type=int, default=-1)
    parser.add_argument("--seed_joint_order", choices=("source_full", "urdf", "auto"), default="source_full")
    parser.add_argument("--surface_seed", type=int, default=0)
    parser.add_argument("--surface_seed_stride", type=int, default=9973)
    parser.add_argument(
        "--object_collision_manifest",
        default="",
        help="Optional CoACD collision_manifest.json passed to synthesis and saved into candidates.",
    )
    parser.add_argument("--synth_extra", default="", help="Extra quoted args passed to synthesize_final_grasp.py.")

    parser.add_argument("--plan_attempts", type=int, default=32)
    parser.add_argument("--planning_workers", type=int, default=1)
    parser.add_argument("--table_clearance_margin", type=float, default=0.002)
    parser.add_argument("--curobo_table_clearance_margin", type=float, default=None)
    parser.add_argument("--grasp_penetration_depth", type=float, default=0.002)
    parser.add_argument("--gravity", type=float, default=1.0)
    parser.add_argument(
        "--bad_z_drop_threshold",
        type=float,
        default=-5.0,
        help="A job is added to the bad-job skip list if no candidate has object_z_drop below this threshold.",
    )
    parser.add_argument(
        "--bad_jobs_file",
        default="",
        help="Where to write bad jobs. Default: <output_root>/bad_jobs_no_candidate_z_drop_below_threshold.json.",
    )
    parser.add_argument(
        "--skip_bad_jobs_file",
        default="",
        help="Optional bad-job skip list JSON generated by --bad_jobs_file.",
    )
    parser.add_argument("--pipeline_extra", default="", help="Extra quoted args passed to run_synth_grasp_pipeline.py.")
    args = parser.parse_args()

    obj_dir = _resolve_path(args.obj_dir)
    joint_dir = _resolve_path(args.joint_dir)
    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute():
        output_root = output_root.resolve()
    synth_root = output_root / "synthesis"
    logs_root = output_root / "dataset_logs"
    output_root.mkdir(parents=True, exist_ok=True)
    synth_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    bad_jobs_file = (
        _resolve_path(args.bad_jobs_file)
        if str(args.bad_jobs_file).strip()
        else output_root / "bad_jobs_no_candidate_z_drop_below_threshold.json"
    )
    skip_bad_jobs_file = _resolve_path(args.skip_bad_jobs_file) if str(args.skip_bad_jobs_file).strip() else None

    objects = _collect_files(obj_dir, OBJ_SUFFIXES, bool(args.recursive))
    seeds = _collect_files(joint_dir, SEED_SUFFIXES, bool(args.recursive))
    if not objects:
        raise FileNotFoundError(f"No object meshes found in {obj_dir}")
    if not seeds:
        raise FileNotFoundError(f"No seed pkl files found in {joint_dir}")
    jobs = _make_pairs(objects, seeds, str(args.pairing))
    if int(args.start_index) > 0:
        jobs = jobs[int(args.start_index) :]
    if int(args.job_limit) > 0:
        jobs = jobs[: int(args.job_limit)]
    if not jobs:
        raise RuntimeError("No jobs selected.")

    started = time.time()
    summary_path = output_root / "dataset_pipeline_summary.json"
    previous_results = []
    completed_by_pair = {}
    if bool(args.resume) and summary_path.exists():
        try:
            previous_summary = _read_json(summary_path)
            previous_results = list(previous_summary.get("jobs", []))
            for item in previous_results:
                if bool(item.get("ok", False)):
                    key = _job_key(item["object_path"], item["seed_pkl"])
                    completed_by_pair[key] = item
            print(f"[DATASET] resume enabled: found {len(completed_by_pair)} completed job(s)", flush=True)
        except Exception as exc:
            print(f"[DATASET][WARN] could not read resume summary {summary_path}: {exc}", flush=True)
    skip_bad_by_pair = set()
    if skip_bad_jobs_file is not None:
        try:
            skip_bad_by_pair = _load_job_key_file(skip_bad_jobs_file)
            print(f"[DATASET] bad-job skip list: found {len(skip_bad_by_pair)} job(s): {skip_bad_jobs_file}", flush=True)
        except Exception as exc:
            print(f"[DATASET][WARN] could not read bad-job skip list {skip_bad_jobs_file}: {exc}", flush=True)
    bad_job_records = {}
    if bad_jobs_file.exists():
        try:
            data = _read_json(bad_jobs_file)
            for item in data.get("jobs", []):
                if isinstance(item, dict) and item.get("object_path") and item.get("seed_pkl"):
                    bad_job_records[_job_key(item["object_path"], item["seed_pkl"])] = item
        except Exception as exc:
            print(f"[DATASET][WARN] could not read existing bad-job file {bad_jobs_file}: {exc}", flush=True)
    results = []
    synth_extra = shlex.split(str(args.synth_extra)) if str(args.synth_extra).strip() else []
    pipeline_extra = shlex.split(str(args.pipeline_extra)) if str(args.pipeline_extra).strip() else []

    for job_idx, (obj_path, seed_pkl) in enumerate(jobs):
        job_name = f"{job_idx:04d}_{_sanitize_name(obj_path.stem)}__{_sanitize_name(seed_pkl.stem)}"
        job_log_dir = logs_root / job_name
        resume_key = _job_key(obj_path, seed_pkl)
        if bool(args.resume) and resume_key in completed_by_pair:
            skipped = dict(completed_by_pair[resume_key])
            skipped["resume_skipped"] = True
            skipped["resume_job_index"] = int(job_idx)
            results.append(skipped)
            print(f"[DATASET] resume skip {job_idx + 1}/{len(jobs)}: obj={obj_path} seed={seed_pkl}", flush=True)
            continue
        if resume_key in skip_bad_by_pair:
            skipped = {
                "job_index": int(job_idx),
                "object_path": str(obj_path),
                "seed_pkl": str(seed_pkl),
                "job_name": job_name,
                "ok": False,
                "bad_job_skip": True,
                "skip_bad_jobs_file": str(skip_bad_jobs_file),
            }
            results.append(skipped)
            print(f"[DATASET] bad-quality skip {job_idx + 1}/{len(jobs)}: obj={obj_path} seed={seed_pkl}", flush=True)
            continue
        print(f"[DATASET] job {job_idx + 1}/{len(jobs)}: obj={obj_path} seed={seed_pkl}", flush=True)
        job_result = {
            "job_index": int(job_idx),
            "object_path": str(obj_path),
            "seed_pkl": str(seed_pkl),
            "job_name": job_name,
            "ok": False,
        }
        try:
            synth_started = time.time()
            synth_cmd = [
                str(args.python),
                str(SYNTH_SCRIPT),
                "--obj_path",
                str(obj_path),
                "--seed_pkl",
                str(seed_pkl),
                "--output_dir",
                str(synth_root),
                "--device",
                str(args.device),
                "--candidate_limit",
                str(args.synth_candidate_limit),
                "--optimization_batch_size",
                str(args.optimization_batch_size),
                "--max_candidate_tasks",
                str(args.max_candidate_tasks),
                "--opt_steps",
                str(args.opt_steps),
                "--opt_lr",
                str(args.opt_lr),
                "--surface_contact_tolerance",
                str(args.surface_contact_tolerance),
                "--holder_object_bottom_margin",
                str(args.holder_object_bottom_margin),
                "--seed_frame",
                str(args.seed_frame),
                "--seed_joint_order",
                str(args.seed_joint_order),
                "--surface_seed",
                str(int(args.surface_seed) + job_idx * int(args.surface_seed_stride)),
            ]
            if str(args.object_collision_manifest).strip():
                synth_cmd.extend(["--object_collision_manifest", str(_resolve_path(args.object_collision_manifest))])
            if bool(args.headless):
                synth_cmd.append("--headless")
            synth_cmd.extend(synth_extra)
            synth_stage = _run_command(
                "synthesize",
                synth_cmd,
                job_log_dir / "00_synthesize.log",
                inactivity_timeout=args.stage_inactivity_timeout,
            )
            candidate_pkl = _find_candidate_from_synth_output(synth_root, obj_path, synth_started)
            job_result["candidate_pkl"] = str(candidate_pkl)
            job_result["synthesize"] = synth_stage
            num_synth_candidates = _read_candidate_count(candidate_pkl)
            job_result["num_synth_candidates"] = int(num_synth_candidates)
            if num_synth_candidates <= 0:
                bad_job_records[resume_key] = {
                    "object_path": str(obj_path),
                    "seed_pkl": str(seed_pkl),
                    "job_name": job_name,
                    "candidate_pkl": str(candidate_pkl),
                    "whole_pipeline_dir": str(candidate_pkl.parent / "whole_pipeline"),
                    "z_drop_threshold": float(args.bad_z_drop_threshold),
                    "num_candidates_with_z_drop": 0,
                    "num_candidates_below_threshold": 0,
                    "best_candidate_rank": None,
                    "best_object_z_drop": None,
                    "reason": "no_feasible_synth_candidates",
                }
                _write_bad_jobs_file(bad_jobs_file, bad_job_records, output_root, float(args.bad_z_drop_threshold))
                job_result["pipeline"] = None
                job_result["pipeline_skipped"] = True
                job_result["skip_reason"] = "no_feasible_synth_candidates"
                job_result["bad_jobs_file"] = str(bad_jobs_file)
                job_result["quality_summary"] = {
                    "z_drop_threshold": float(args.bad_z_drop_threshold),
                    "num_candidates_with_z_drop": 0,
                    "num_candidates_below_threshold": 0,
                    "best_candidate_rank": None,
                    "best_object_z_drop": None,
                    "bad_no_candidate_below_threshold": True,
                }
                job_result["ok"] = True
                print(
                    f"[DATASET] skip pipeline: no feasible synthesized candidates in {candidate_pkl}",
                    flush=True,
                )
                results.append(job_result)
                with summary_path.open("w") as f:
                    json.dump(
                        _jsonable(
                            {
                                "format": "fingereye.dataset_grasp_pipeline.summary.v1",
                                "output_root": str(output_root),
                                "bad_jobs_file": str(bad_jobs_file),
                                "skip_bad_jobs_file": str(skip_bad_jobs_file) if skip_bad_jobs_file is not None else None,
                                "bad_z_drop_threshold": float(args.bad_z_drop_threshold),
                                "num_bad_jobs": int(len(bad_job_records)),
                                "obj_dir": str(obj_dir),
                                "joint_dir": str(joint_dir),
                                "pairing": str(args.pairing),
                                "num_jobs_total": int(len(jobs)),
                                "num_jobs_completed": int(len(results)),
                                "num_success": int(sum(1 for item in results if bool(item.get("ok", False)))),
                                "elapsed_wall_time": float(time.time() - started),
                                "jobs": results,
                            }
                        ),
                        f,
                        indent=2,
                    )
                continue

            pipeline_cmd = [
                str(args.python),
                str(PIPELINE_SCRIPT),
                "--candidate_pkl",
                str(candidate_pkl),
                "--device",
                str(args.device),
                "--candidate_limit",
                str(args.pipeline_candidate_limit),
                "--plan_attempts",
                str(args.plan_attempts),
                "--planning_workers",
                str(args.planning_workers),
                "--table_clearance_margin",
                str(args.table_clearance_margin),
                "--grasp_penetration_depth",
                str(args.grasp_penetration_depth),
                "--gravity",
                str(args.gravity),
                "--stage_inactivity_timeout",
                str(args.stage_inactivity_timeout),
            ]
            _add_scalar(pipeline_cmd, "--curobo_table_clearance_margin", args.curobo_table_clearance_margin)
            if bool(args.headless):
                pipeline_cmd.append("--headless")
            if not bool(args.save_video):
                pipeline_cmd.append("--no_video")
            pipeline_cmd.extend(["--video_policy", str(args.video_policy)])
            pipeline_cmd.extend(pipeline_extra)
            pipeline_stage = _run_command(
                "pipeline",
                pipeline_cmd,
                job_log_dir / "01_pipeline.log",
                inactivity_timeout=args.stage_inactivity_timeout,
            )
            job_result["pipeline"] = pipeline_stage
            job_result["pipeline_summary"] = str(candidate_pkl.parent / "pipeline_summary.json")
            job_result["motion_dir"] = str(candidate_pkl.parent / "motion_plans")
            job_result["static_rollout_dir"] = None
            job_result["gravity_check_dir"] = None
            job_result["whole_pipeline_dir"] = str(candidate_pkl.parent / "whole_pipeline")
            quality = _quality_summary_from_candidate_dir(candidate_pkl.parent, float(args.bad_z_drop_threshold))
            job_result["quality_summary"] = {
                k: v for k, v in quality.items() if k != "rollouts"
            }
            if bool(quality["bad_no_candidate_below_threshold"]):
                bad_job_records[resume_key] = {
                    "object_path": str(obj_path),
                    "seed_pkl": str(seed_pkl),
                    "job_name": job_name,
                    "candidate_pkl": str(candidate_pkl),
                    "whole_pipeline_dir": str(candidate_pkl.parent / "whole_pipeline"),
                    "z_drop_threshold": float(args.bad_z_drop_threshold),
                    "num_candidates_with_z_drop": int(quality["num_candidates_with_z_drop"]),
                    "num_candidates_below_threshold": int(quality["num_candidates_below_threshold"]),
                    "best_candidate_rank": quality["best_candidate_rank"],
                    "best_object_z_drop": quality["best_object_z_drop"],
                    "reason": "no_candidate_object_z_drop_below_threshold",
                }
            else:
                bad_job_records.pop(resume_key, None)
            _write_bad_jobs_file(bad_jobs_file, bad_job_records, output_root, float(args.bad_z_drop_threshold))
            job_result["bad_jobs_file"] = str(bad_jobs_file)
            job_result["ok"] = True
        except Exception as exc:
            job_result["error"] = str(exc)
            print(f"[DATASET][ERROR] job failed: {job_name}: {exc}", flush=True)
            if bool(args.stop_on_failure):
                results.append(job_result)
                break
        results.append(job_result)
        with summary_path.open("w") as f:
            json.dump(
                _jsonable(
                    {
                        "format": "fingereye.dataset_grasp_pipeline.summary.v1",
                        "output_root": str(output_root),
                        "bad_jobs_file": str(bad_jobs_file),
                        "skip_bad_jobs_file": str(skip_bad_jobs_file) if skip_bad_jobs_file is not None else None,
                        "bad_z_drop_threshold": float(args.bad_z_drop_threshold),
                        "num_bad_jobs": int(len(bad_job_records)),
                        "obj_dir": str(obj_dir),
                        "joint_dir": str(joint_dir),
                        "pairing": str(args.pairing),
                        "num_jobs_total": int(len(jobs)),
                        "num_jobs_completed": int(len(results)),
                        "num_success": int(sum(1 for item in results if bool(item.get("ok", False)))),
                        "elapsed_wall_time": float(time.time() - started),
                        "jobs": results,
                    }
                ),
                f,
                indent=2,
            )

    summary = {
        "format": "fingereye.dataset_grasp_pipeline.summary.v1",
        "output_root": str(output_root),
        "synthesis_root": str(synth_root),
        "logs_root": str(logs_root),
        "bad_jobs_file": str(bad_jobs_file),
        "skip_bad_jobs_file": str(skip_bad_jobs_file) if skip_bad_jobs_file is not None else None,
        "bad_z_drop_threshold": float(args.bad_z_drop_threshold),
        "num_bad_jobs": int(len(bad_job_records)),
        "obj_dir": str(obj_dir),
        "joint_dir": str(joint_dir),
        "pairing": str(args.pairing),
        "num_objects": int(len(objects)),
        "num_seeds": int(len(seeds)),
        "num_jobs_total": int(len(jobs)),
        "num_jobs_completed": int(len(results)),
        "num_success": int(sum(1 for item in results if bool(item.get("ok", False)))),
        "elapsed_wall_time": float(time.time() - started),
        "jobs": results,
    }
    _write_bad_jobs_file(bad_jobs_file, bad_job_records, output_root, float(args.bad_z_drop_threshold))
    with summary_path.open("w") as f:
        json.dump(_jsonable(summary), f, indent=2)
    print(json.dumps(_jsonable(summary), indent=2), flush=True)
    print(f"[DATASET] saved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
