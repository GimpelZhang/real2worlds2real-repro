#!/usr/bin/env python3
"""A1-3: 5 USDZ scenes in Isaac Sim 6.2 headless (load/prims/physics/render) + evidence."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from PIL import Image, ImageStat

UP = Path("/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real")
ARENA = "/mnt/assets/simpraxis/isaac/IsaacLab-Arena"
ISAAC_PY = "/mnt/venvs/isaac-arena/bin/python"
SCENES = ["gear-train.usdz", "nesting-cups.usdz", "peg-in-hole.usdz",
          "reed-diffuser.usdz", "threaded-water-bottle.usdz"]
WORKERS = [
    ("/home/vipuser/sim-praxis/scripts/track/s2r1/isaac_physx_probe.py", None),
]


def main():
    run = Path("/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-3")
    visuals = Path("/mnt/artifacts/simpraxis/rsi_s2r1/visuals")
    run.mkdir(parents=True, exist_ok=True)
    visuals.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    env.update({"OMNI_KIT_ACCEPT_EULA": "YES", "ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "N",
                "REAL2SIM_ISAAC_PROFILE": "6.2"})
    results = []
    for sc in SCENES:
        stem = sc.replace(".usdz", "")
        out_dir = run / "renders" / stem
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        jout = run / f"scene_{stem}.json"
        cmd = [ISAAC_PY, str(Path(__file__).with_name("usdz_scene_worker.py")),
               str(UP / "examples/assets" / sc), str(out_dir), str(jout)]
        cp = subprocess.run(cmd, cwd=ARENA, env=env, capture_output=True, text=True, timeout=300)
        (run / f"scene_{stem}.log").write_text(cp.stdout + "\n" + cp.stderr, encoding="utf-8")
        if not jout.is_file():
            results.append({"scene": sc, "open_stage": False, "error": cp.stderr[-300:], "rc": cp.returncode})
            print("FAILED", sc, cp.returncode, cp.stderr[-200:], flush=True)
            continue
        r = json.loads(jout.read_text(encoding="utf-8"))
        rgb = r.get("rgb_files") or []
        keyframe = None
        if rgb:
            src = Path(rgb[-1])
            dst = visuals / f"A1-3_{stem}.png"
            shutil.copy2(src, dst)
            img = Image.open(dst).convert("RGB")
            stat = ImageStat.Stat(img)
            r["keyframe_png"] = str(dst)
            r["keyframe_size"] = list(img.size)
            r["keyframe_mean_rgb"] = [round(x, 2) for x in stat.mean]
            r["keyframe_std_rgb"] = [round(x, 2) for x in stat.stddev]
            keyframe = str(dst)
        r["scene_sha256"] = hashlib.sha256((UP / "examples/assets" / sc).read_bytes()).hexdigest()
        r["scene_bytes"] = (UP / "examples/assets" / sc).stat().st_size
        r["keyframe_nonblank"] = bool(keyframe and max(r.get("keyframe_std_rgb", [0])) > 1.0)
        results.append(r)
        print("SCENE", sc, "open", r["open_stage"], "prims", r["prims"], "rb", r["rigid_bodies"],
              "finite", r["transforms_finite"], "render", r["render_ok"], flush=True)
    loaded = sum(1 for r in results if r.get("open_stage"))
    prims_ok = sum(1 for r in results if r.get("prims", 0) > 0)
    finite = sum(1 for r in results if r.get("transforms_finite"))
    rendered = sum(1 for r in results if r.get("keyframe_nonblank"))
    checks = {
        "loaded_eq_5": loaded == 5,
        "prims_exist_eq_5": prims_ok == 5,
        "physics_step_finite_eq_5": finite == 5 and all(r.get("timeline_time_s", 0) > 0 for r in results),
        "min_per_scene_keyframes_ge_1": rendered == 5,
        "total_keyframes_ge_5": rendered >= 5,
    }
    out = {"schema": "simpraxis.s2r1.a13_result.v1", "item": "A1-3",
           "pass": all(checks.values()), "checks": checks,
           "counts": {"loaded": loaded, "prims_ok": prims_ok, "finite": finite, "rendered": rendered},
           "scenes": results, "engine": "Isaac Sim 6.2.0 / Isaac Lab 3 / Warp 1.17.0",
           "gpu": "NVIDIA A800-SXM4-40GB"}
    (run / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pass": out["pass"], "checks": checks, "counts": out["counts"]}, ensure_ascii=False))
    return 0 if out["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
