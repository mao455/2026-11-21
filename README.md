# FingerEye / XHand two-stage grasping

Linux, NVIDIA RTX GPU, Isaac Sim **5.1**, Isaac Lab **2.3**, Python **3.11**. Use the Isaac Lab Python environment, retain its torch, then run `pip install -r requirements.txt`. Install system `bubblewrap` (`sudo apt install bubblewrap`). No other checkout or archived output is required.

```bash
python run_grasp.py --robot-urdf robots/xhand/hand.urdf
python run_grasp.py --robot-urdf robots/xhand/hand.urdf --case-file examples/protrusion/case.json --objects examples/protrusion/objects.json
```

One entry and one shared policy. Default fixture is the 24 × 28 × 30 mm box. Outputs go to ignored `outputs/<timestamp>/`; `--output` requires a new directory. Swap hands with `--robot-urdf robots/wuji/hand.urdf` or your own URDF and adjacent meshes. URDF tree joints and relative/package mesh paths are supported; closed chains and mimic/coupled actuation are unsupported. Existing virtual six-axis palm chains are normalized; otherwise a floating palm is added. Camera poses come from exposure-time measured-q FK and static calibration, not object truth. `calibration/` contains nominal simulation calibration, not hardware measurements. Wuji's asset license is retained in `robots/wuji/LICENSE`.

Read these files first:

| File | Role |
| --- | --- |
| `run_grasp.py` | Asset preparation and normal reset → worker → scorer entry |
| `strategy.py` | Shared RGB/HSV geometry, contact selection, IK and checked approach; observation admission reserves compute for IK |
| `rgb_local.py`, `rgb_surface.py`, `observed_surface.py` | Native RGB material-point matching/triangulation and local occupancy; HSV fallback when paired RGB sidewalls are unknown |
| `two_stage.py`, `digit_motion.py` | Freeze geometry in world coordinates; per-finger encoder obstruction, bounded IK/preload, trial/full lift and release/regrasp |
| `worker.py`, `host.py`, `sandbox.py` | Policy-module packaging and isolated sensor interface; no simulator/object assets in policy sandbox |
| `hand_runtime.py`, `hand_description.py` | URDF/FK, meshes, camera mounts and common hand interface |
| `sim_backend.py`, `sim_env/`, `evaluator.py`, `geometry.py` | Isaac/PhysX, independent recording, original scoring and geometry |

The implementation is extracted from **two_stage_blind_v11_six_camera_budget** (actual frozen strategy SHA256 `3f3864a2ac96f43e52d960ce2d39455a4c0203bcdcfc17551bedc098cf96cb2c`). Retired visual/truth lift controllers and unreachable experiments have been removed. Sparse RGB reconstruction is experimental: the recorded successful box runs used HSV occupancy fallback, with no reliable paired RGB sidewall planes entering IK.

Before freezing, only initial overhead RGB, six thumb/index FingerEye RGB streams, measured q/qvel, commands, URDF and static calibration are available. The last checked approach freezes the model. The worker then supplies **only step/time/q/qvel** until full release. New images and caches are blocked; independent recording continues. Contact is inferred from near-sidewall sustained requested inward movement, low measured movement/velocity and unachieved target. It is not measured force. Each finger retains a **4.5 mm** cumulative nominal target-offset cap; additional preload is bounded at **3 mm**, without resetting the ledger. One blocked finger holds while the other advances. Maximum three actual grasps. Additional observation admission stops at 150 worker CPU seconds or 2400 refinement physics steps; an admitted action may finish later. Original limits: 24000 physics steps, 600 worker CPU seconds, 2300 wall seconds. The shared two-slot simulator queue is retained.

Physics 120 Hz, command/proprioception 20 Hz, cameras 30 fps; not a wall-clock real-time guarantee. Original `lift30_no_drop_v1`: commanded rise ≥29.5 mm, final continuous 2 seconds object **root origin** rise ≥28 mm and table clearance ≥5 mm, geometry valid throughout. Rotation stability is diagnostic, not a passing requirement; a rotating box's root rise differs from center-of-mass rise. Truth and native contacts are evaluator-only.

Results (first-grasp / whole episode; old and released versions are separate):

| Version / fixture | Success | Regrasps | Final 2 s minimum root rise |
| --- | --- | --- | --- |
| Earlier v10, protrusion original/translation/yaw | 2/3 / 2/3 | 0/1/0 | 28.942 / −0.100 / 29.444 mm |
| Frozen v11, box original/translation/yaw | 3/3 / 3/3 | 0/0/0 | 29.628 / 44.570 / 29.773 mm |
| Release clean-checkout regression | Running | — | — |

The box translation's geometry-center rise was 24.632 mm despite root rise 44.570 mm; this is original-score success, not a ≥28 mm center-rise claim. Historical v10/v11 rows precede release cleanup and are not a success rate measured on this checkout.

Reproduce the three protrusion conditions by replacing `case.json` with `translation.json` or `yaw.json`. Box conditions are `examples/box/case.json`, `translation.json`, `yaw.json` with default objects manifest. Seeds: protrusion 16111/16112/16113, box 21070/21071/21072; mass 7 g, friction 0.82, RGB noise 0. Translation offset is (+0.5, −0.5) mm and yaw perturbation +0.05 rad relative to each original. Geometry, assets and seeds are simulator inputs; policy receives images only.

Support modules implement finite contact surfaces, hand mechanics, path checks, public observation validation and independent diagnostics. `robots/`, `calibration/`, `config/`, `examples/`, `xhand_collision.*` and `selfcollisions.json` are runtime assets; authored collision acceleration is used only on an exact source match, otherwise URDF conversion is used. FingerEye assets and shared-interface work retain their upstream provenance in Git history; Wuji assets retain their supplied license. No additional license is granted for third-party assets.
