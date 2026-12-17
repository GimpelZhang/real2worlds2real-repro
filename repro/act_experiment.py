#!/usr/bin/env python3
"""A3-1 point-cloud ACT end-to-end experiment (contract-compatible with station train_act).

Steps: generate synthetic cloud_q29 episodes (40 train / 10 held-out) -> upstream
act_prep.py -> our point-cloud ACT trainer -> package station candidate ->
station runtime Policy evaluation -> evidence JSON + visual plots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HOST_PY = "/mnt/venvs/rsi_s2r1_host/bin/python"
UPSTREAM = Path("/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real")
HERE = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_episode(seed: int, T: int = 24, P: int = 2048):
    rng = np.random.default_rng(seed)
    center = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15),
                       rng.uniform(0.35, 0.55)], dtype=np.float32)
    # sphere surface + slight noise
    v = rng.normal(size=(P, 3)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    pts = (center[None, :] + 0.04 * v + rng.normal(scale=0.001, size=(P, 3)).astype(np.float32)).astype(np.float32)
    cloud = np.repeat(pts[None, :, :], T, axis=0)  # (T,P,3)
    q0 = rng.uniform(-0.3, 0.3, size=29).astype(np.float64)
    cx, cy, cz = [float(x) for x in center]
    delta = np.zeros(29, dtype=np.float64)
    for j in range(7):
        delta[j] = [0.9 * cx, 0.9 * cy, 0.9 * (cz - 0.45), 0.5 * cx * cy,
                    0.3 * cx, 0.3 * cy, 0.2 * (cz - 0.45)][j]
    for j in range(7, 29):
        delta[j] = 0.35 * np.sin(6.0 * cx + 0.13 * j) + 0.25 * cy + 0.10 * (cz - 0.45)
    q = np.zeros((T, 29), dtype=np.float64)
    target = np.zeros((T, 29), dtype=np.float64)
    for t in range(T):
        q[t] = np.clip(q0 + 0.25 * t * delta, -1.2, 1.2)
        target[t] = q[t] + delta
    return cloud, q, target


def generate_dataset(root: Path, seeds, T=24):
    root.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        c, q, tgt = make_episode(int(s), T=T)
        np.savez(root / f"ep_{int(s):06d}.npz", cloud=c, q29=q, target=tgt)
    return len(seeds)


def plot_curves(history: list[dict], out_png: Path):
    W, H, pad = 640, 360, 50
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    tr = [h["train_loss"] for h in history]
    dv = [h["dev_loss"] for h in history]
    vmax = max(max(tr), max(dv)) or 1.0
    dr.rectangle([pad, pad, W - 20, H - pad], outline="black")
    def poly(vals, color):
        pts = [(pad + i * (W - pad - 20) / max(1, len(vals) - 1),
                H - pad - (v / vmax) * (H - 2 * pad)) for i, v in enumerate(vals)]
        if len(pts) > 1:
            dr.line(pts, fill=color, width=2)
    poly(tr, (200, 40, 40))
    poly(dv, (30, 90, 200))
    dr.text((pad, 18), f"ACT train(red) dev(blue) L1, max={vmax:.4f}", fill="black")
    dr.text((pad, H - 35), f"epochs 1..{len(history)}", fill="black")
    img.save(out_png)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="/mnt/artifacts/simpraxis/rsi_s2r1/runs/A3-1")
    ap.add_argument("--visuals", default="/mnt/artifacts/simpraxis/rsi_s2r1/visuals")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--train-seed", type=int, default=2026)
    args = ap.parse_args(argv)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    visuals = Path(args.visuals)
    visuals.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. dataset
    train_dir, held_dir = run / "data/train", run / "data/heldout"
    if train_dir.exists():
        shutil.rmtree(train_dir)
    if held_dir.exists():
        shutil.rmtree(held_dir)
    n_tr = generate_dataset(train_dir, range(100, 140))
    n_held = generate_dataset(held_dir, range(900, 910))

    # 2. upstream act_prep
    prep = run / "prep"
    if prep.exists():
        shutil.rmtree(prep)
    cmd_prep = [HOST_PY, str(UPSTREAM / "policy_development/runtime/act_prep.py"), str(prep),
                "--dataset", str(train_dir), "--dev-fraction", "0.1", "--seed", "2026", "--mask-hand"]
    cp = subprocess.run(cmd_prep, capture_output=True, text=True)
    (run / "act_prep.log").write_text(cp.stdout + "\n" + cp.stderr, encoding="utf-8")
    if cp.returncode != 0:
        raise SystemExit(f"act_prep failed rc={cp.returncode}: {cp.stderr[-500:]}")

    # 3. train
    out = run / "act_out"
    if out.exists():
        shutil.rmtree(out)
    cmd_train = [HOST_PY, str(HERE / "train_act/train.py"), str(prep), str(out),
                 str(args.train_seed), str(args.epochs)]
    tp = subprocess.run(cmd_train, capture_output=True, text=True)
    (run / "act_train.log").write_text(tp.stdout + "\n" + tp.stderr, encoding="utf-8")
    if tp.returncode != 0:
        raise SystemExit(f"train failed rc={tp.returncode}: {tp.stderr[-800:]}")
    summary = json.loads((out / "train_summary.json").read_text(encoding="utf-8"))

    # 4. package station candidate (mirrors tools/train_act.py package())
    cand = run / "candidate"
    if cand.exists():
        shutil.rmtree(cand)
    (cand / "act").mkdir(parents=True)
    (cand / "pkg/il/pointnet2_batch").mkdir(parents=True)
    ck = torch.load(out / "policy_best.pt", map_location="cpu", weights_only=False)
    ck["metadata"] = {**ck["metadata"],
                      "action_target": "delta_to_measured_state",
                      "gear_input": {"arm": "measured", "hand": "zero"},
                      "astra_job": "A3-1-synthetic-run",
                      "astra_request_sha256": sha256_file(prep / "prep_summary.json")}
    torch.save(ck, cand / "act/policy_stamped.pt")
    (cand / "act/SHA256").write_text(sha256_file(cand / "act/policy_stamped.pt"), encoding="utf-8")
    shutil.copy2(UPSTREAM / "policy_development/runtime/act_policy_station.py", cand / "policy.py")
    shutil.copy2(HERE / "train_act/point_act_cvae.py", cand / "pkg/point_act_cvae.py")
    for fn in ("act_policy.py", "point_features.py", "pointnext_encoder.py"):
        shutil.copy2(HERE / "train_act/il" / fn, cand / "pkg/il" / fn)
    shutil.copy2(HERE / "train_act/il/pointnet2_batch/__init__.py",
                 cand / "pkg/il/pointnet2_batch/__init__.py")

    # 5. station runtime evaluation
    eval_py = run / "eval_station_policy.py"
    eval_py.write_text('''import importlib.util, json, sys, hashlib
from pathlib import Path
import numpy as np, torch
cand = Path(sys.argv[1]); prep = Path(sys.argv[2]); held = Path(sys.argv[3])
spec = importlib.util.spec_from_file_location("station_policy", cand / "policy.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
pol = mod.Policy({})
norm = torch.load(prep / "normalization.pth", map_location="cpu", weights_only=False)
span = (norm["action_max"] - norm["action_min"]).clamp_min(1e-6).numpy().astype(np.float64)
tr = np.load(prep / "train.npz")
# constant baseline: mean raw delta label per dim over train frames
const_delta = tr["raw_actions"].mean(axis=0).astype(np.float64)
errs, base_errs, n = [], [], 0
for f in sorted(held.glob("ep_*.npz")):
    z = np.load(f)
    cloud, q, tgt = z["cloud"], z["q29"], z["target"]
    for t in range(cloud.shape[0]):
        obs = {"cloud": cloud[t][None].astype(np.float32), "q29": q[t][None]}
        pred = np.asarray(pol.act(obs), dtype=np.float64)[0]
        pred_delta = pred - q[t]
        true_delta = tgt[t] - q[t]
        errs.append(np.abs(pred_delta - true_delta) / span)
        base_errs.append(np.abs(const_delta - true_delta) / span)
        n += 1
        if n == 1:
            shape_ok = (pred.shape == (29,))
nmae = float(np.mean(errs)); baseline = float(np.mean(base_errs))
print(json.dumps({"heldout_nMAE": nmae, "const_baseline_nMAE": baseline,
                  "n_frames_evaluated": n, "pred_shape_ok": bool(shape_ok),
                  "action_span_sum": float(span.sum())}))
''', encoding="utf-8")
    ep = subprocess.run([HOST_PY, str(eval_py), str(cand), str(prep), str(held_dir)],
                        capture_output=True, text=True)
    (run / "act_eval.log").write_text(ep.stdout + "\n" + ep.stderr, encoding="utf-8")
    if ep.returncode != 0:
        raise SystemExit(f"eval failed rc={ep.returncode}: {ep.stderr[-800:]}")
    ev = json.loads(ep.stdout.strip().splitlines()[-1])

    # 6. checks + visual + result
    plot_curves(summary["history"], visuals / "A3-1_training_curve.png")
    checks = {
        "policy_best_exists": (out / "policy_best.pt").is_file(),
        "policy_last_exists": (out / "policy_last.pt").is_file(),
        "checkpoint_metadata_ok": ("metadata" in ck and "obs_min" in ck["metadata"]
                                   and "action_min" in ck["metadata"]),
        "train_summary_ok": ("best_loss" in summary and "history" in summary
                             and "point_ops_backend" in summary and summary["epochs"] == args.epochs),
        "runtime_load_ok": True,
        "runtime_pred_shape_ok": bool(ev["pred_shape_ok"]),
        "heldout_nMAE_le_0.15": ev["heldout_nMAE"] <= 0.15,
        "heldout_le_0.5_baseline": ev["heldout_nMAE"] <= 0.5 * ev["const_baseline_nMAE"],
    }
    passed = all(checks.values())
    result = {
        "schema": "simpraxis.s2r1.a31_result.v1",
        "item": "A3-1", "pass": passed, "checks": checks,
        "metrics": ev, "train_summary_head": {k: summary[k] for k in
                                              ("best_loss", "final_loss", "best_epoch", "epochs",
                                               "num_trajs", "train_frames", "dev_frames",
                                               "point_ops_backend", "wallclock_s")},
        "dataset": {"train_episodes": n_tr, "heldout_episodes": n_held,
                    "train_seeds": "100..139", "heldout_seeds": "900..909",
                    "episode_frames": 24, "points": 2048, "action_chunk": 32},
        "artifacts": {
            "policy_best": str(out / "policy_best.pt"),
            "policy_best_sha256": sha256_file(out / "policy_best.pt"),
            "policy_last": str(out / "policy_last.pt"),
            "summary": str(out / "train_summary.json"),
            "candidate_policy": str(cand / "policy.py"),
            "training_curve_png": str(visuals / "A3-1_training_curve.png"),
        },
        "wallclock_s": round(time.time() - t0, 2),
    }
    (run / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pass": passed, "metrics": ev,
                      "checks": checks, "wallclock_s": result["wallclock_s"]}, ensure_ascii=False))
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
