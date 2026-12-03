"""Check the supplied assets, then optionally load and step MuJoCo headlessly.

This verifies the original classroom model, not Advanced task completion.
Run from any directory; project paths are resolved relative to this script.
"""

from __future__ import annotations

import argparse
import ast
from importlib import metadata
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "starter" / "week12"
MODEL = STARTER / "models" / "push_scene.xml"
JOINTS = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
)


def inspect_assets() -> dict:
    """Read XML and verify dependencies without importing simulation libraries."""
    documents = {}

    def visit(path: Path) -> None:
        path = path.resolve()
        path.relative_to(STARTER.resolve())
        if path in documents:
            return
        document = ET.parse(path).getroot()
        documents[path] = document
        for include in document.iter("include"):
            visit(path.parent / include.attrib["file"])

    visit(MODEL)
    # The supplied XMLs share one model directory and compiler meshdir=assets.
    mesh_dirs = {
        element.attrib["meshdir"]
        for document in documents.values()
        for element in document.iter("compiler") if "meshdir" in element.attrib
    }
    if mesh_dirs != {"assets"}:
        raise ValueError(f"Review changed compiler mesh directories: {mesh_dirs}")
    assets = set()
    for path, document in documents.items():
        for asset_block in document.iter("asset"):
            for element in asset_block:
                if "file" not in element.attrib:
                    continue
                directory = path.parent / "assets" if element.tag == "mesh" else path.parent
                asset = (directory / element.attrib["file"]).resolve()
                asset.relative_to(STARTER.resolve())
                if not asset.is_file():
                    raise FileNotFoundError(f"Missing model asset: {asset}")
                assets.add(asset)
    joint_names = {
        element.get("name") for document in documents.values()
        for element in document.iter("joint") if element.get("name")
    }
    actuator_names = {
        element.get("name") for document in documents.values()
        for block in document.iter("actuator") for element in block
    }
    if not set(JOINTS) <= joint_names or not set(JOINTS) <= actuator_names:
        raise ValueError("The classroom model is missing a required joint or actuator")
    placeholders = []
    python_files = list((STARTER / "week12_sac").glob("*.py"))
    for path in python_files:
        text = path.read_text(encoding="utf-8")
        ast.parse(text, filename=str(path))
        for number, line in enumerate(text.splitlines(), 1):
            if "raise NotImplementedError" in line:
                placeholders.append(f"{path.relative_to(ROOT).as_posix()}:{number}")
    versions = {}
    for package in ("numpy", "mujoco", "gymnasium", "PyYAML", "stable-baselines3", "torch"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "xml_files": len(documents),
        "referenced_assets": len(assets),
        "required_joints_and_actuators": list(JOINTS),
        "package_versions": versions,
        "classroom_todo_locations": placeholders,
        "advanced_task_verified": False,
    }


def inspect_runtime() -> dict:
    """Forward kinematics, gripper motion and a short neutral physics check."""
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)

    def object_id(kind, name: str) -> int:
        result = int(mujoco.mj_name2id(model, kind, name))
        if result < 0:
            raise ValueError(f"Missing MuJoCo object: {name}")
        return result

    joint_ids = [object_id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS]
    actuator_ids = [object_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in JOINTS]
    qpos_addresses = model.jnt_qposadr[joint_ids]
    initial = np.asarray([-5.21229e-05, -0.767110505, 1.51528516, 0.0, 0.0, 0.2])
    # Match the classroom preparation pose. No policy and no renderer are used.
    data.qpos[qpos_addresses] = initial
    data.ctrl[actuator_ids] = initial
    mujoco.mj_forward(model, data)
    tip_id = object_id(mujoco.mjtObj.mjOBJ_SITE, "moving_fingertip")
    base_id = object_id(mujoco.mjtObj.mjOBJ_SITE, "baseframe")
    gripper_id = joint_ids[-1]
    gripper_address = int(qpos_addresses[-1])
    samples = []
    low, high = model.jnt_range[gripper_id]
    for angle in np.linspace(low, high, 5):
        data.qpos[gripper_address] = angle
        mujoco.mj_forward(model, data)
        rotation = data.site_xmat[base_id].reshape(3, 3)
        tip_base = rotation.T @ (data.site_xpos[tip_id] - data.site_xpos[base_id])
        samples.append({"gripper_qpos_rad": float(angle), "moving_tip_base_m": tip_base.tolist()})
    displacement = float(np.linalg.norm(
        np.asarray(samples[-1]["moving_tip_base_m"]) - samples[0]["moving_tip_base_m"]
    ))
    if not np.isfinite(displacement) or displacement <= 1e-6:
        raise ValueError("Gripper endpoint sweep produced no finite fingertip motion")
    mujoco.mj_resetData(model, data)
    data.qpos[qpos_addresses] = initial
    data.ctrl[actuator_ids] = initial
    mujoco.mj_forward(model, data)
    for _ in range(100):
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise ValueError("Non-finite state during the neutral physics check")
    if np.any(data.warning.number):
        raise RuntimeError(f"MuJoCo warnings during physics check: {data.warning.number.tolist()}")
    return {
        "mujoco_version": mujoco.__version__,
        "model_loaded": True,
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "physics_steps": 100,
        "simulation_time_s": float(data.time),
        "gripper_endpoint_motion_m": displacement,
        "gripper_forward_kinematics": samples,
        "grasp_verified": False,
        "note": "Endpoint FK motion and finite neutral dynamics do not demonstrate grasping or actuator tracking.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-only", action="store_true", help="Check source and assets without MuJoCo")
    parser.add_argument("--output", type=Path, help="Save this inspection report as JSON")
    args = parser.parse_args()
    report = {"status": "failed"}
    exit_code = 1
    try:
        report["static"] = inspect_assets()
        if not args.static_only:
            report["runtime"] = inspect_runtime()
        report["status"] = "static_only_passed" if args.static_only else "model_check_passed"
        exit_code = 0
    except (ImportError, OSError, ValueError, RuntimeError, ET.ParseError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
