#!/usr/bin/env python3
"""A1-1: real2sim-harness object workspace + Blender editable asset + 2 parameterized cousins.

Reference implementation of the commands used for runs/A1-1 (upstream harness external-agent
interface: task init -> write build_scene() scripts -> task call run_blender).
Usage: host python repro/asset_build_experiment.py [--run-dir ...]
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw

HOST_PY = "/mnt/venvs/rsi_s2r1_host/bin/python"
HARNESS = "/mnt/venvs/rsi_s2r1_host/bin/real2sim-harness"
UP = Path("/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real")
BLENDER = "/mnt/assets/simpraxis/rsi_s2r1/blender/blender"
HERE = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-1")
    a = ap.parse_args()
    run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
    ref = run / "reference_mug.png"
    if not ref.exists():
        img = Image.new("RGB", (512, 512), "white"); d = ImageDraw.Draw(img)
        d.rounded_rectangle([150, 180, 360, 420], radius=20, fill=(190, 40, 40), outline=(80, 20, 20), width=4)
        d.ellipse([150, 160, 360, 210], fill=(230, 90, 90), outline=(80, 20, 20), width=4)
        d.arc([340, 230, 450, 370], start=-70, end=70, fill=(80, 20, 20), width=18)
        img.save(ref)
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = f"{UP}/real2sim/src:{UP}/policy_development/src:{UP}/end_to_end/src"
    def harness(*args):
        return subprocess.run([HARNESS, *map(str, args)], cwd=str(UP), env=env, capture_output=True, text=True)
    if not (run / "harness_runs").exists():
        cp = harness("task", "init", "--reference", ref, "--objective",
                     "Build an editable red mug with a cylindrical body and a handle.",
                     "--runs", run / "harness_runs", "--blender", BLENDER, "--asset-kind", "rigid")
        (run / "harness_init.log").write_text(cp.stdout + cp.stderr)
        assert cp.returncode == 0, cp.stderr[-500:]
    runs = sorted((run / "harness_runs").glob("run-*"))
    assert runs, "no harness run"
    task = runs[-1]
    ws = task / "workspace"
    for script, req_name, plan in [
            ("build_mug.py", "run_blender_req.json", "Editable rigid mug from analytic primitives"),
            ("build_mug_cousin1.py", "run_blender_cousin1.json", "Functional cousin variant 1"),
            ("build_mug_cousin2.py", "run_blender_cousin2.json", "Functional cousin variant 2")]:
        shutil.copy2(HERE / "assets" / script, ws / script)
        if not (ws / req_name).exists():
            (ws / req_name).write_text(json.dumps({"script_path": script, "plan": plan, "change_summary": "scripted"}))
        cp = harness("task", "call", task, "run_blender", "--request", ws / req_name)
        assert cp.returncode == 0, cp.stderr[-500:]
    print(json.dumps({"task": str(task), "attempts": sorted(p.name for p in (task / "attempts").iterdir())}))
    return 0

if __name__ == "__main__":
    sys.exit(main())
