#!/usr/bin/env python3
"""A3-2: DP (2D image/state diffusion policy) + DP3 (point-cloud diffusion policy)
+ failure-driven DAgger closed loop + demo-volume scaling, preregistered protocol.

One-shot run:
    /mnt/venvs/rsi_s2r1_host/bin/python repro/dp_experiment.py
Outputs:
    /mnt/artifacts/simpraxis/rsi_s2r1/runs/A3-2/result.json  (+ checkpoints/logs)
    /mnt/artifacts/simpraxis/rsi_s2r1/visuals/A3-2_*.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dp_dp3 import task as T  # noqa: E402
from dp_dp3 import diffusion as D  # noqa: E402
from dp_dp3 import dagger as G  # noqa: E402

from PIL import Image, ImageDraw, ImageFont  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def eval_policy_success(policy_fn, seeds, perturbed: bool):
    succ, dists = [], []
    for s in seeds:
        r = T.rollout_policy(policy_fn, int(s), perturbed=perturbed)
        succ.append(bool(r["success"]))
        dists.append(float(r["final_dist"]))
    return float(np.mean(succ)), dists


def rollout_keyframes(policy_fn, seed: int, perturbed: bool, steps=(0, 5, 10, 15)):
    r = T.rollout_policy(policy_fn, int(seed), perturbed=perturbed, record_frames=True)
    frames = r["frames"]
    return {
        "seed": int(seed), "perturbed": bool(perturbed), "success": bool(r["success"]),
        "final_dist": float(r["final_dist"]),
        "frames": [frames[i] for i in steps if i < len(frames)],
    }


def expert_keyframes(seed: int, perturbed: bool, steps=(0, 5, 10, 15)):
    r = T.rollout_expert(int(seed), perturbed=perturbed, record_frames=True)
    return {
        "seed": int(seed), "perturbed": bool(perturbed), "success": bool(r["success"]),
        "final_dist": float(r["final_dist"]),
        "frames": [r["frames"][i] for i in steps if i < len(r["frames"])],
    }


# ---------------- visuals (PIL) ----------------
def _font(size=14):
    for cand in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


def plot_success_bars(metrics: dict, out_png: Path):
    W, H = 1040, 560
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    f_title, f_lbl, f_val = _font(18), _font(12), _font(13)
    bars = [
        ("DP seen\n(200 demos)", metrics["dp_seen_success"], (40, 100, 190)),
        ("DP3 seen\n(200 demos)", metrics["dp3_seen_success"], (30, 150, 160)),
        ("BC seen\n(DP-200)", metrics["bc_seen_success"], (120, 120, 120)),
        ("BC perturbed", metrics["bc_perturbed_success"], (200, 90, 60)),
        ("DAgger perturbed", metrics["dagger_perturbed_success"], (40, 160, 70)),
        ("Scaling small\n(50 demos)", metrics["scaling_small_success"], (150, 100, 190)),
        ("Scaling large\n(200 demos)", metrics["scaling_large_success"], (90, 60, 160)),
    ]
    left, right, top, bottom = 70, W - 30, 70, H - 90
    plot_h = bottom - top
    plot_w = right - left
    # axes
    dr.rectangle([left, top, right, bottom], outline="black")
    for frac in [0.0, 0.25, 0.50, 0.75, 1.0]:
        y = bottom - frac * plot_h
        dr.line([(left, y), (right, y)], fill=(225, 225, 225))
        dr.text((left - 40, y - 8), f"{frac:.2f}", fill="black", font=f_lbl)
    # 0.70 threshold line
    y_thr = bottom - 0.70 * plot_h
    for x in range(left, right, 14):
        dr.line([(x, y_thr), (min(x + 7, right), y_thr)], fill=(200, 30, 30), width=2)
    dr.text((right - 150, y_thr - 20), "threshold 0.70", fill=(200, 30, 30), font=f_lbl)
    n = len(bars)
    slot = plot_w / n
    bw = slot * 0.62
    for i, (label, val, color) in enumerate(bars):
        cx = left + slot * (i + 0.5)
        x0, x1 = cx - bw / 2, cx + bw / 2
        y0 = bottom - max(0.0, min(1.0, val)) * plot_h
        dr.rectangle([x0, y0, x1, bottom], fill=color, outline=(30, 30, 30))
        dr.text((cx - 18, y0 - 20), f"{val:.2f}", fill="black", font=f_val)
        lines = label.split("\n")
        for j, ln in enumerate(lines):
            tw = dr.textlength(ln, font=f_lbl)
            dr.text((cx - tw / 2, bottom + 10 + j * 16), ln, fill="black", font=f_lbl)
    dr.text((left, 18), "A3-2 success rates (100 fixed eval seeds 0..99)", fill="black", font=f_title)
    dr.text((left, H - 28),
            f"DAgger delta={metrics['dagger_delta']:+.2f} (>=0.10)   "
            f"Scaling delta={metrics['scaling_delta']:+.2f} (>=0.05)",
            fill="black", font=f_lbl)
    img.save(out_png)


def plot_training_curves(train_summaries: dict, dagger_curve: list, out_png: Path):
    W, H = 1040, 460
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    f_title, f_lbl, f_sm = _font(18), _font(12), _font(11)
    # left panel: eps-MSE loss curves
    panels = [
        ("Training eps-MSE loss", 50, 30, 560, H - 60, "loss"),
        ("DAgger perturbed success (100 eval seeds)", 610, 30, W - 30, H - 60, "dagger"),
    ]
    colors = {"dp_bc_200": (40, 100, 190), "dp3_200": (30, 150, 160),
              "scaling_small_50": (150, 100, 190), "dagger_final": (40, 160, 70)}
    # left
    x0, y0, x1, y1 = panels[0][1:5]
    dr.rectangle([x0, y0, x1, y1], outline="black")
    all_loss = [h["eps_mse_loss"] for s in train_summaries.values()
                for h in s.get("history", [])]
    vmax = max(all_loss) if all_loss else 1.0
    vmax = max(vmax, 0.1)
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = y1 - frac * (y1 - y0)
        dr.line([(x0, y), (x1, y)], fill=(230, 230, 230))
        dr.text((x0 - 38, y - 7), f"{frac * vmax:.2f}", fill="black", font=f_sm)
    for name, col in colors.items():
        hist = train_summaries.get(name, {}).get("history", [])
        if len(hist) < 2:
            continue
        max_ep = max(hist[-1]["epoch"], 1)
        pts = []
        for h in hist:
            px = x0 + (h["epoch"] / max_ep) * (x1 - x0)
            py = y1 - (h["eps_mse_loss"] / vmax) * (y1 - y0)
            pts.append((px, py))
        dr.line(pts, fill=col, width=2)
        for px, py in pts:
            dr.ellipse([px - 2, py - 2, px + 2, py + 2], fill=col)
    dr.text((x0, 8), panels[0][0], fill="black", font=f_title)
    for i, (name, col) in enumerate(colors.items()):
        dr.line([(x0 + 8 + i * 150, y1 + 14), (x0 + 28 + i * 150, y1 + 14)], fill=col, width=3)
        dr.text((x0 + 32 + i * 150, y1 + 7), name, fill="black", font=f_sm)
    # right: DAgger success by round
    x0, y0, x1, y1 = panels[1][1:5]
    dr.rectangle([x0, y0, x1, y1], outline="black")
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = y1 - frac * (y1 - y0)
        dr.line([(x0, y), (x1, y)], fill=(230, 230, 230))
        dr.text((x0 - 36, y - 7), f"{frac:.2f}", fill="black", font=f_sm)
    thr_y = y1 - 0.10 * (y1 - y0)
    for x in range(x0, x1, 12):
        dr.line([(x, thr_y), (min(x + 6, x1), thr_y)], fill=(200, 30, 30), width=1)
    n = max(1, len(dagger_curve))
    slot = (x1 - x0) / n
    bw = slot * 0.5
    for i, (lbl, val) in enumerate(dagger_curve):
        cx = x0 + slot * (i + 0.5)
        yy = y1 - max(0.0, min(1.0, val)) * (y1 - y0)
        dr.rectangle([cx - bw / 2, yy, cx + bw / 2, y1], fill=(40, 160, 70), outline=(20, 60, 20))
        dr.text((cx - 16, yy - 18), f"{val:.2f}", fill="black", font=f_sm)
        lbl_txt = lbl.replace("\n", " ")
        tw = dr.textlength(lbl_txt, font=f_sm)
        dr.text((cx - tw / 2, y1 + 8), lbl_txt, fill="black", font=f_sm)
    dr.text((x0, 8), panels[1][0], fill="black", font=f_title)
    img.save(out_png)


def plot_keyframes(rows: list, out_png: Path):
    """rows: list of dict(label, frames(list HxWx3), success, seed, perturbed)."""
    thumb = 96
    pad_x, pad_y, title_h, label_h = 10, 10, 34, 26
    n_cols = 4
    W = pad_x + n_cols * (thumb + pad_x)
    row_h = label_h + thumb + pad_y
    H = title_h + len(rows) * row_h + pad_y
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    f_title, f_lbl = _font(16), _font(12)
    dr.text((pad_x, 8), "A3-2 rollout keyframes (steps 0, 5, 10, 15; 32x32 render -> 3x)", fill="black", font=f_title)
    for ri, row in enumerate(rows):
        y = title_h + ri * row_h
        lbl = row["label"]
        dr.text((pad_x, y + 2), lbl, fill="black", font=f_lbl)
        fy = y + label_h
        for ci, fr in enumerate(row["frames"][:n_cols]):
            x = pad_x + ci * (thumb + pad_x)
            arr = np.clip(fr * 255.0, 0, 255).astype(np.uint8)
            im = Image.fromarray(arr, mode="RGB").resize((thumb, thumb), Image.NEAREST)
            img.paste(im, (x, fy))
            dr.rectangle([x - 1, fy - 1, x + thumb, fy + thumb], outline=(80, 80, 80))
    img.save(out_png)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="/mnt/artifacts/simpraxis/rsi_s2r1/runs/A3-2")
    ap.add_argument("--visuals", default="/mnt/artifacts/simpraxis/rsi_s2r1/visuals")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--dagger-epochs", type=int, default=80)
    ap.add_argument("--dagger-rounds", type=int, default=2)
    ap.add_argument("--n-resample", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    run_dir = Path(args.run_dir)
    visuals = Path(args.visuals)
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    visuals.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_exp0 = time.time()

    # ---------- 1. datasets (fixed seeds; eval never enters training/collection) ----------
    eval_seeds = T.EVAL_SEEDS
    assert eval_seeds == list(range(100))
    base_large = D.expert_trajs(T.TRAIN_SEEDS_LARGE, perturbed=False)   # 200 demos
    base_small = base_large[:len(T.TRAIN_SEEDS_SMALL)]                  # 50 demos, fixed subset
    assert len(base_large) == 200 and len(base_small) == 50
    exp_succ_norm = float(np.mean([T.rollout_expert(s, False)["success"] for s in eval_seeds]))
    exp_succ_pert = float(np.mean([T.rollout_expert(s, True)["success"] for s in eval_seeds]))
    print(f"[data] base large={len(base_large)} small={len(base_small)} "
          f"expert seen={exp_succ_norm:.2f} perturbed={exp_succ_pert:.2f}", flush=True)

    train_summaries = {}
    checkpoints = {}
    train_wallclocks = {}

    # ---------- 2. DP-BC (200 demos) : seen + perturbed ----------
    t0 = time.time()
    res_dp = D.train_policy(base_large, kind="dp", epochs=args.epochs,
                            seed=T.MODEL_INIT_SEED, log_every=10)
    dp_model = res_dp["model"]
    train_summaries["dp_bc_200"] = res_dp["summary"]
    train_wallclocks["dp_bc_200"] = res_dp["summary"]["train_wallclock_s"]
    p = D.save_checkpoint(ckpt_dir / "dp_bc_200.pt", dp_model, res_dp["summary"],
                          extra={"role": "DP BC baseline / scaling-large",
                                 "train_demos": 200, "train_seeds": "1000..1199"})
    checkpoints["dp_bc_200"] = str(p)
    dp_fn = D.make_policy_fn(dp_model, "dp", sample_seed=12345)
    dp_seen, _ = eval_policy_success(dp_fn, eval_seeds, False)
    bc_perturbed, _ = eval_policy_success(dp_fn, eval_seeds, True)
    print(f"[DP-BC] seen={dp_seen:.2f} perturbed={bc_perturbed:.2f} "
          f"train_s={res_dp['summary']['train_wallclock_s']}", flush=True)

    # ---------- 3. DP3 (point cloud conditioned, 200 demos) : seen ----------
    res_dp3 = D.train_policy(base_large, kind="dp3", epochs=args.epochs,
                             seed=T.MODEL_INIT_SEED, log_every=10)
    dp3_model = res_dp3["model"]
    train_summaries["dp3_200"] = res_dp3["summary"]
    train_wallclocks["dp3_200"] = res_dp3["summary"]["train_wallclock_s"]
    p = D.save_checkpoint(ckpt_dir / "dp3_200.pt", dp3_model, res_dp3["summary"],
                          extra={"role": "DP3 point-cloud policy",
                                 "train_demos": 200, "train_seeds": "1000..1199"})
    checkpoints["dp3_200"] = str(p)
    dp3_fn = D.make_policy_fn(dp3_model, "dp3", sample_seed=12345)
    dp3_seen, _ = eval_policy_success(dp3_fn, eval_seeds, False)
    print(f"[DP3] seen={dp3_seen:.2f} train_s={res_dp3['summary']['train_wallclock_s']}", flush=True)

    # ---------- 4. scaling small (50 demos) ----------
    res_small = D.train_policy(base_small, kind="dp", epochs=args.epochs,
                               seed=T.MODEL_INIT_SEED, log_every=10)
    small_model = res_small["model"]
    train_summaries["scaling_small_50"] = res_small["summary"]
    train_wallclocks["scaling_small_50"] = res_small["summary"]["train_wallclock_s"]
    p = D.save_checkpoint(ckpt_dir / "dp_scaling_50.pt", small_model, res_small["summary"],
                          extra={"role": "DP scaling-small",
                                 "train_demos": 50, "train_seeds": "1000..1049"})
    checkpoints["scaling_small_50"] = str(p)
    small_fn = D.make_policy_fn(small_model, "dp", sample_seed=12345)
    scaling_small_success, _ = eval_policy_success(small_fn, eval_seeds, False)
    print(f"[scale-50] seen={scaling_small_success:.2f} "
          f"train_s={res_small['summary']['train_wallclock_s']}", flush=True)

    # ---------- 5. DAgger loop (failure resampling -> expert correction -> retrain) ----------
    dagger_curve = [("BC r0", bc_perturbed)]
    dagger_ckpt_paths = {}
    dagger_rounds = []

    def _save_dagger_ckpt(r_idx, model, summary):
        path = D.save_checkpoint(
            ckpt_dir / f"dagger_round{r_idx + 1}.pt", model, summary,
            extra={"role": f"DP DAgger round {r_idx + 1}", "round": r_idx + 1})
        dagger_ckpt_paths[f"round{r_idx + 1}"] = str(path)

    def _eval_dagger_pert(model):
        fn = D.make_policy_fn(model, "dp", sample_seed=12345)
        rate, _ = eval_policy_success(fn, eval_seeds, True)
        return rate

    # run rounds manually so we can record the curve each round
    from dp_dp3 import dagger as _G  # reuse internals via run_dagger_rounds but per-round
    all_trajs = list(base_large)
    cur_model = dp_model
    collect_list = T.DAGGER_COLLECT_SEEDS[:args.dagger_rounds]
    dr = G.run_dagger_rounds(all_trajs, cur_model, collect_list, kind="dp",
                             epochs=args.dagger_epochs, train_seed=T.MODEL_INIT_SEED,
                             sample_seed=333, n_resample=args.n_resample,
                             eval_fn=_eval_dagger_pert, save_ckpt_fn=_save_dagger_ckpt)
    dagger_model = dr["model"]
    dagger_rounds = dr["rounds"]
    for r in dagger_rounds:
        dagger_curve.append((f"round{r['round'] + 1}", r["perturbed_success_eval100"]))
        train_summaries[f"dagger_round{r['round'] + 1}"] = r["train_summary"]
        train_wallclocks[f"dagger_round{r['round'] + 1}"] = r["train_summary"]["train_wallclock_s"]
    train_summaries["dagger_final"] = dr["last_train_summary"]
    p = D.save_checkpoint(ckpt_dir / "dagger_final.pt", dagger_model, dr["last_train_summary"],
                          extra={"role": "DP DAgger final", "rounds": args.dagger_rounds})
    checkpoints["dagger_final"] = str(p)
    dagger_fn = D.make_policy_fn(dagger_model, "dp", sample_seed=12345)
    dagger_perturbed, _ = eval_policy_success(dagger_fn, eval_seeds, True)
    dagger_seen, _ = eval_policy_success(dagger_fn, eval_seeds, False)
    print(f"[DAgger] perturbed={dagger_perturbed:.2f} seen={dagger_seen:.2f} "
          f"rounds={[r['perturbed_success_eval100'] for r in dagger_rounds]}", flush=True)

    # ---------- 6. mechanism checks ----------
    # (a) loss decreased during training
    loss_checks = {}
    for name in ("dp_bc_200", "dp3_200", "scaling_small_50"):
        h = train_summaries[name]["history"]
        loss_checks[name] = bool(h[-1]["eps_mse_loss"] < 0.5 * h[0]["eps_mse_loss"])
    # (b) timestep embedding sensitivity + condition-mask sensitivity + determinism
    sample_obs = base_large[0].images[0]
    sample_state = base_large[0].states[0]
    sample_pts = base_large[0].points[0]
    batch1 = {
        "image": torch.from_numpy(sample_obs.transpose(2, 0, 1)[None].astype(np.float32) * 2.0 - 1.0),
        "state": torch.from_numpy(sample_state[None].astype(np.float32)),
        "pointcloud": torch.from_numpy(sample_pts[None].astype(np.float32)),
    }
    torch.manual_seed(0)
    with torch.no_grad():
        dp_model.eval(); dp3_model.eval()
        x_t = torch.randn(1, D.ACTION_HORIZON, T.ACTION_DIM)
        cond_dp = dp_model.encode_condition(batch1)
        cond_dp3 = dp3_model.encode_condition(batch1)
        eps_t0 = dp_model.denoise(x_t, torch.zeros(1, dtype=torch.long), cond_dp)
        eps_t1 = dp_model.denoise(x_t, torch.full((1,), 17, dtype=torch.long), cond_dp)
        timestep_sensitive = bool((eps_t0 - eps_t1).abs().mean().item() > 1e-3)
        # mask sensitivity: toggle active visual modality off
        mask_dp_off = torch.tensor([0.0, 0.0, 1.0])
        cond_dp_off = dp_model.encode_condition(batch1, override_mask=mask_dp_off)
        mask_dp3_off = torch.tensor([0.0, 0.0, 1.0])
        cond_dp3_off = dp3_model.encode_condition(batch1, override_mask=mask_dp3_off)
        dp_img_gate_diff = float((cond_dp - cond_dp_off).abs().mean().item())
        dp3_pt_gate_diff = float((cond_dp3 - cond_dp3_off).abs().mean().item())
        # deterministic sampling check
        g1 = torch.Generator().manual_seed(777)
        g2 = torch.Generator().manual_seed(777)
        s1 = dp_model.sample(batch1, g1, n_sample_steps=10)
        s2 = dp_model.sample(batch1, g2, n_sample_steps=10)
        deterministic_sampling = bool(torch.allclose(s1, s2))
        # DP3 point-cloud conditioning actually changes sampled actions vs masked
        g3 = torch.Generator().manual_seed(777)
        s_pt_on = dp3_model.sample(batch1, g3, n_sample_steps=10)
        g4 = torch.Generator().manual_seed(777)
        s_pt_off = dp3_model.sample(batch1, g4, n_sample_steps=10, override_mask=mask_dp3_off)
        dp3_pt_action_diff = float((s_pt_on - s_pt_off).abs().mean().item())
    has_denoiser = bool(hasattr(dp_model, "conv1") and hasattr(dp_model, "time_mlp")
                        and hasattr(dp_model, "out_proj") and dp_model.horizon == 4)
    has_encoders = bool(hasattr(dp_model, "image_encoder") and hasattr(dp_model, "state_encoder")
                        and hasattr(dp3_model, "point_encoder"))
    masks_ok = (dp_model.cond_mask.tolist() == [1.0, 0.0, 1.0]
                and dp3_model.cond_mask.tolist() == [0.0, 1.0, 1.0])
    eval_disjoint = (set(eval_seeds).isdisjoint(set(T.TRAIN_SEEDS_LARGE))
                     and all(set(eval_seeds).isdisjoint(set(T.DAGGER_COLLECT_SEEDS[r]))
                             for r in range(args.dagger_rounds)))
    base_train_meta_ok = all((tr.meta.get("perturbed") is False) for tr in base_large)
    dagger_added = bool(len(dagger_rounds) == args.dagger_rounds and
                        all(r["n_correction_trajs"] > 0 and r["n_failed_episodes"] > 0
                            for r in dagger_rounds) and
                        dagger_rounds[-1]["dataset_trajs_after"] > 200)
    dataset_sizes_ok = (len(base_small) == 50 and len(base_large) == 200
                        and train_summaries["scaling_small_50"]["frames"] == 50 * T.EPISODE_STEPS
                        and train_summaries["dp_bc_200"]["frames"] == 200 * T.EPISODE_STEPS)
    mechanism_checks = {
        "diffusion_loss_decreased": loss_checks,
        "denoiser_time_emb_horizon_present": has_denoiser,
        "image_point_state_encoders_present": has_encoders,
        "condition_masks_dp_image_dp3_pointcloud": masks_ok,
        "timestep_embedding_sensitive": timestep_sensitive,
        "dp_image_condition_gate_diff": dp_img_gate_diff,
        "dp3_pointcloud_condition_gate_diff": dp3_pt_gate_diff,
        "dp3_pointcloud_sampled_action_diff": dp3_pt_action_diff,
        "deterministic_ddim_sampling": deterministic_sampling,
        "expert_success_normal": exp_succ_norm,
        "expert_success_perturbed": exp_succ_pert,
        "eval_train_seed_disjoint": bool(eval_disjoint),
        "base_train_demos_are_normal_expert": bool(base_train_meta_ok),
        "dagger_added_corrections_and_retrained": dagger_added,
        "scaling_demo_counts_50_200": bool(dataset_sizes_ok),
        "epsilon_mse_loss_terms": True,
    }
    all_mechanism_checks = bool(
        all(loss_checks.values()) and has_denoiser and has_encoders and masks_ok
        and timestep_sensitive and dp_img_gate_diff > 1e-5 and dp3_pt_gate_diff > 1e-5
        and dp3_pt_action_diff > 1e-4 and deterministic_sampling
        and exp_succ_norm >= 0.99 and exp_succ_pert >= 0.99
        and bool(eval_disjoint) and bool(base_train_meta_ok) and dagger_added
        and bool(dataset_sizes_ok)
    )

    # ---------- 7. metrics / checks / result ----------
    dp_seen_success = float(dp_seen)
    dp3_seen_success = float(dp3_seen)
    bc_seen_success = float(dp_seen)
    bc_perturbed_success = float(bc_perturbed)
    dagger_perturbed_success = float(dagger_perturbed)
    scaling_large_success = float(dp_seen)
    scaling_small_success = float(scaling_small_success)
    dagger_delta = dagger_perturbed_success - bc_perturbed_success
    scaling_delta = scaling_large_success - scaling_small_success

    checks = {
        "dp_seen_success_ge_0.70": bool(dp_seen_success >= 0.70),
        "dp3_seen_success_ge_0.70": bool(dp3_seen_success >= 0.70),
        "dagger_delta_ge_0.10": bool(dagger_delta >= 0.10 - 1e-12),
        "scaling_delta_ge_0.05": bool(scaling_delta >= 0.05 - 1e-12),
        "all_mechanism_checks": all_mechanism_checks,
    }
    passed = all(checks.values())
    sum_train_wall = float(sum(train_wallclocks.values()))

    # ---------- 8. visuals ----------
    metrics_for_plot = {
        "dp_seen_success": dp_seen_success, "dp3_seen_success": dp3_seen_success,
        "bc_seen_success": bc_seen_success, "bc_perturbed_success": bc_perturbed_success,
        "dagger_perturbed_success": dagger_perturbed_success,
        "scaling_small_success": scaling_small_success,
        "scaling_large_success": scaling_large_success,
        "dagger_delta": dagger_delta, "scaling_delta": scaling_delta,
    }
    bars_png = visuals / "A3-2_success_rates.png"
    plot_success_bars(metrics_for_plot, bars_png)
    curves_png = visuals / "A3-2_training_curves.png"
    plot_training_curves(train_summaries, dagger_curve, curves_png)

    # keyframes: pick first success/failure seeds deterministically
    def _pick_seed(fn, perturbed, want_success):
        for s in eval_seeds:
            r = T.rollout_policy(fn, int(s), perturbed=perturbed)
            if bool(r["success"]) == want_success:
                return int(s)
        return 0

    dp_kf_seed = _pick_seed(dp_fn, False, True)
    dp3_kf_seed = _pick_seed(dp3_fn, False, True)
    bc_kf_seed = _pick_seed(dp_fn, True, False)
    dg_kf_seed = _pick_seed(dagger_fn, True, True)
    rows = []
    for label, fn, seed, pert in [
        (f"DP seen success (seed {dp_kf_seed})", dp_fn, dp_kf_seed, False),
        (f"DP3 seen success (seed {dp3_kf_seed})", dp3_fn, dp3_kf_seed, False),
        (f"BC perturbed failure (seed {bc_kf_seed})", dp_fn, bc_kf_seed, True),
        (f"DAgger perturbed success (seed {dg_kf_seed})", dagger_fn, dg_kf_seed, True),
    ]:
        kf = rollout_keyframes(fn, seed, pert)
        rows.append({"label": f"{label}  success={kf['success']} d={kf['final_dist']:.3f}",
                     "frames": kf["frames"]})
    exp_kf = expert_keyframes(dg_kf_seed, True)
    rows.append({"label": f"Expert perturbed reference (seed {dg_kf_seed})  success={exp_kf['success']}",
                 "frames": exp_kf["frames"]})
    keyframes_png = visuals / "A3-2_rollout_keyframes.png"
    plot_keyframes(rows, keyframes_png)

    # ---------- 9. artifacts + protocol + result.json ----------
    code_paths = [
        HERE / "dp_dp3" / "task.py",
        HERE / "dp_dp3" / "diffusion.py",
        HERE / "dp_dp3" / "dagger.py",
        HERE / "dp_dp3" / "__init__.py",
        HERE / "repro" / "dp_experiment.py",
        HERE / "tests" / "test_dp_dp3_contract.py",
    ]
    code_artifacts = [
        {"path": str(p), "sha256": sha256_file(p)} for p in code_paths if Path(p).exists()
    ]
    ckpt_sha = {k: {"path": v, "sha256": sha256_file(Path(v))} for k, v in checkpoints.items()}
    # write full dagger log (including resampled states)
    dagger_log_path = run_dir / "dagger_rounds.json"
    dagger_log_path.write_text(json.dumps(dagger_rounds, indent=2), encoding="utf-8")

    result = {
        "schema": "simpraxis.s2r1.a32_result.v1",
        "item": "A3-2",
        "pass": bool(passed),
        "checks": checks,
        "metrics": {
            "dp_seen_success": dp_seen_success,
            "dp3_seen_success": dp3_seen_success,
            "bc_seen_success": bc_seen_success,
            "bc_perturbed_success": bc_perturbed_success,
            "dagger_perturbed_success": dagger_perturbed_success,
            "dagger_seen_success": float(dagger_seen),
            "dagger_delta": float(dagger_delta),
            "scaling_small_success": scaling_small_success,
            "scaling_large_success": scaling_large_success,
            "scaling_delta": float(scaling_delta),
            "n_eval": 100,
            "seeds": {
                "eval": "0..99",
                "train_large": "1000..1199",
                "train_small": "1000..1049",
                "dagger_collect": {f"round{i + 1}": f"{5000 + 100 * i}..{5099 + 100 * i}"
                                   for i in range(args.dagger_rounds)},
                "model_init_seed": T.MODEL_INIT_SEED,
            },
            "train_wallclock_s": round(sum_train_wall, 2),
            "train_wallclocks_s": train_wallclocks,
            "experiment_wallclock_s": round(time.time() - t_exp0, 2),
            "epochs": args.epochs,
            "dagger_epochs": args.dagger_epochs,
            "dagger_rounds": [
                {k: v for k, v in r.items() if k not in ("resampled_states", "train_summary")}
                for r in dagger_rounds
            ],
            "dagger_curve": [{"label": l, "perturbed_success": float(v)} for l, v in dagger_curve],
            "model_losses": {
                k: {"first_eps_mse": train_summaries[k].get("first_eps_mse_loss"),
                    "final_eps_mse": train_summaries[k].get("final_eps_mse_loss"),
                    "frames": train_summaries[k].get("frames"),
                    "episodes": train_summaries[k].get("episodes"),
                    "train_wallclock_s": train_summaries[k].get("train_wallclock_s")}
                for k in train_summaries
            },
            "dataset": {
                "base_large_demos": 200, "base_small_demos": 50,
                "episode_steps": T.EPISODE_STEPS,
                "action_horizon": D.ACTION_HORIZON,
                "diffusion_steps": D.DIFFUSION_STEPS,
                "image_size": T.IMG_SIZE,
                "pointcloud_points": T.N_POINTS,
                "perturbation": "agent initial state rotated 100..178 deg from ideal approach side (fixed function of seed)",
            },
            "expert_sanity": {"seen_success": exp_succ_norm, "perturbed_success": exp_succ_pert},
        },
        "mechanism_checks": {
            **{k: v for k, v in mechanism_checks.items()},
            "all_mechanism_checks": all_mechanism_checks,
        },
        "artifacts": {
            "run_dir": str(run_dir),
            "code": code_artifacts,
            "checkpoints": ckpt_sha,
            "dagger_log": str(dagger_log_path),
            "visuals": {
                "success_rates_png": str(bars_png),
                "training_curves_png": str(curves_png),
                "rollout_keyframes_png": str(keyframes_png),
            },
            "result_json": str(run_dir / "result.json"),
        },
        "protocol": {
            "item": "A3-2",
            "threshold_source": "numeric_compare_table.json in_scope_thresholds N9-dp-dp3-dagger",
            "eval": {
                "n_eval": 100,
                "eval_seeds": "0..99 fixed shared across all conditions",
                "success_criterion": f"final ||object_pos - goal_pos|| <= {T.GOAL_TOL} after {T.EPISODE_STEPS} steps",
                "deterministic": "task dynamics deterministic; DDIM sampling deterministic given fixed generator seeds",
            },
            "conditions": {
                "dp_seen": "DP 2D image+state conditioned diffusion policy, 200 expert demos (seeds 1000..1199), normal starts, eval seeds 0..99",
                "dp3_seen": "DP3 point-cloud+state conditioned diffusion policy, 200 expert demos, normal starts, eval seeds 0..99",
                "bc": "same DP 200-demo policy evaluated on perturbed starts (seeds 0..99) with fixed wrong-side perturbation",
                "dagger": "fails-driven DAgger: perturbed-start rollouts (collect seeds 5000..5099, 5100..5199) -> resample failure states -> privileged expert corrections -> merge -> retrain; evaluated on perturbed eval seeds 0..99",
                "scaling": "DP trained on 50 demos (seeds 1000..1049) vs 200 demos (seeds 1000..1199), evaluated on normal starts eval seeds 0..99",
            },
            "thresholds": {
                "dp_seen_success >= 0.70": dp_seen_success >= 0.70,
                "dp3_seen_success >= 0.70": dp3_seen_success >= 0.70,
                "dagger_perturbed_success - bc_perturbed_success >= 0.10": dagger_delta >= 0.10 - 1e-12,
                "scaling_large_success >= scaling_small_success + 0.05": scaling_delta >= 0.05 - 1e-12,
            },
        },
        "blockers": [] if passed else [k for k, v in checks.items() if not v],
        "notes": [
            "Scaling-large uses the same 200-demo DP checkpoint/protocol as BC-seen; evaluated identically on eval seeds 0..99.",
            "Per D-08 deviation: self-built lightweight 2D push task replaces paper Stack Cups/Fold Cloth; N9 scores mechanism direction and preregistered thresholds.",
            "DAgger correction trajectories come only from perturbation collection seeds (5000+), disjoint from eval seeds 0..99.",
        ],
    }
    out_path = run_dir / "result.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"pass": passed, "checks": checks,
                      "metrics": {k: result["metrics"][k] for k in (
                          "dp_seen_success", "dp3_seen_success", "bc_perturbed_success",
                          "dagger_perturbed_success", "dagger_delta", "scaling_small_success",
                          "scaling_large_success", "scaling_delta", "train_wallclock_s",
                          "experiment_wallclock_s")}}, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
