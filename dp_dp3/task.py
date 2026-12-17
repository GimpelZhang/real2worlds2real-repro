"""A3-2 lightweight 2D tabletop push task with scripted privileged expert.

The task intentionally creates a distribution-shift setting for DAgger: expert
demonstrations start the agent *behind* the object relative to the goal (normal
distribution). Evaluated "perturbed" starts place the agent on the wrong side /
lateral side of the object (fixed perturbation function of the seed), requiring
a multi-step detour around the object before pushing; a policy trained only on
normal expert demos tends to push the object the wrong way or collide.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# ---------- fixed task constants (shared by all conditions) ----------
WORKSPACE = 1.0
EPISODE_STEPS = 16
MAX_STEP = 0.075
CONTACT_DIST = 0.078
PUSH_GAIN = 1.0
OBJ_HALF = 0.045
GOAL_TOL = 0.05
AGENT_R = 0.030
GOAL_R = 0.050
IMG_SIZE = 32
STATE_DIM = 9
ACTION_DIM = 2
N_POINTS = 64

# fixed evaluation / training seed partitions (preregistered eval protocol)
EVAL_SEEDS = list(range(0, 100))
TRAIN_SEEDS_LARGE = list(range(1000, 1200))   # 200 demos
TRAIN_SEEDS_SMALL = list(range(1000, 1050))   # 50 demos (subset)
DAGGER_COLLECT_SEEDS = [list(range(5000 + 100 * r, 5100 + 100 * r)) for r in range(4)]
MODEL_INIT_SEED = 20261217


# ---------- geometry / dynamics ----------
def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.zeros_like(v)
    return v / n


def _rot(v: np.ndarray, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], dtype=np.float64)


def sample_layout(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic object + goal positions from a seed (shared for paired runs)."""
    rng = np.random.default_rng(int(seed))
    q = rng.uniform(0.32, 0.68, size=2)
    for _ in range(200):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(0.26, 0.44)
        g = q + dist * np.array([math.cos(ang), math.sin(ang)])
        if np.all(g > 0.09) and np.all(g < 0.91):
            return q.astype(np.float64), g.astype(np.float64)
    # fallback toward workspace centre (rare)
    g = np.clip(q + 0.30 * _unit(np.array([0.5, 0.5]) - q), 0.1, 0.9)
    return q.astype(np.float64), g.astype(np.float64)


def sample_start(seed: int, perturbed: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (p0, q, g). `perturbed` moves agent start to the wrong/lateral side."""
    q, g = sample_layout(seed)
    rng = np.random.default_rng(int(seed) + (7919 if perturbed else 0))
    u = _unit(g - q)                 # push direction
    behind = -u                      # ideal approach direction
    if not perturbed:
        theta = rng.normal(0.0, 0.20)      # small jitter behind object
        radius = rng.uniform(0.095, 0.115)
    else:
        side = -1.0 if rng.random() < 0.5 else 1.0
        theta = side * rng.uniform(1.75, 3.10)   # 100..178 deg from behind
        theta += rng.normal(0.0, 0.12)
        radius = rng.uniform(0.10, 0.125)
    p0 = q + radius * _rot(behind, theta)
    p0 = np.clip(p0, 0.03, 0.97)
    return p0.astype(np.float64), q, g


def env_step(p: np.ndarray, q: np.ndarray, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 2D push dynamics: agent moves, object pushed when contacted."""
    a = np.asarray(action, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n > MAX_STEP:
        a = a * (MAX_STEP / n)
    p_new = np.clip(p + a, 0.02, 0.98)
    q_new = q.copy()
    if _norm(p_new - q) < CONTACT_DIST and float(np.dot(a, q - p)) > 0.0:
        q_new = np.clip(q + PUSH_GAIN * a, 0.03, 0.97)
    return p_new, q_new


def expert_action(p: np.ndarray, q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Privileged scripted expert: orbit behind object, then push to goal."""
    diff = g - q
    dg = _norm(diff)
    if dg < GOAL_TOL * 0.75:
        return np.zeros(2, dtype=np.float64)
    u = diff / dg
    perp = np.array([-u[1], u[0]], dtype=np.float64)
    rel = p - q
    r_p = _norm(rel)
    along = float(np.dot(rel, u))
    lateral = float(np.dot(rel, perp))
    # aligned behind object -> push along goal direction
    if along < -0.005 and abs(lateral) < 0.022 and 0.05 < r_p <= 0.13:
        return u * MAX_STEP
    # if inside object / very close, step radially outward first
    if r_p < 0.085:
        return _unit(rel) * MAX_STEP
    # orbit around the object on radius R until reaching the behind direction
    phi_p = math.atan2(rel[1], rel[0])
    phi_b = math.atan2(-u[1], -u[0])
    dphi = math.atan2(math.sin(phi_b - phi_p), math.cos(phi_b - phi_p))
    if abs(dphi) > 0.30:
        side = 1.0 if dphi > 0 else -1.0
        tang = np.array([-math.sin(phi_p), math.cos(phi_p)]) * side
        radial = _unit(rel) if r_p > 0.13 else np.zeros(2)
        if r_p < 0.125:
            radial = _unit(rel)
        elif r_p > 0.150:
            radial = -_unit(rel)
        d = _unit(0.85 * tang + 0.55 * radial)
        return d * MAX_STEP
    behind = q - u * 0.088
    d = behind - p
    n = _norm(d)
    if n < 1e-6:
        return u * MAX_STEP
    return d / n * min(MAX_STEP, n)


def _point_segment_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return _norm(pt - a)
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / denom))
    return _norm(pt - (a + t * ab))


# ---------- observation rendering / point cloud / normalization ----------
_IMG_Y, _IMG_X = np.meshgrid(
    np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32),
    np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32), indexing="ij")
# image rows = y (top=0), cols = x


def render_image(p: np.ndarray, q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """32x32x3 deterministic RGB image, values in [0,1]. Row 0 = y 0."""
    img = np.empty((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    img[..., 0] = 0.90
    img[..., 1] = 0.91
    img[..., 2] = 0.94
    # subtle tabletop texture (deterministic)
    tex = 0.025 * np.sin(_IMG_X * 18.0 + 0.7) * np.cos(_IMG_Y * 15.0 - 0.3)
    img += tex[..., None]
    # goal (green disc, soft ring)
    dg = np.sqrt((_IMG_X - g[0]) ** 2 + (_IMG_Y - g[1]) ** 2)
    m_goal = dg < GOAL_R
    img[m_goal] = np.array([0.10, 0.72, 0.22], dtype=np.float32)
    ring = (dg >= GOAL_R) & (dg < GOAL_R + 0.015)
    img[ring] = np.array([0.25, 0.55, 0.30], dtype=np.float32)
    # object (red square)
    m_obj = (np.abs(_IMG_X - q[0]) < OBJ_HALF) & (np.abs(_IMG_Y - q[1]) < OBJ_HALF)
    img[m_obj] = np.array([0.82, 0.15, 0.12], dtype=np.float32)
    # agent (blue disc on top)
    da = np.sqrt((_IMG_X - p[0]) ** 2 + (_IMG_Y - p[1]) ** 2)
    m_agent = da < AGENT_R
    img[m_agent] = np.array([0.12, 0.28, 0.88], dtype=np.float32)
    return np.clip(img, 0.0, 1.0)


_FIB_N = 24
_FIB_I = np.arange(_FIB_N, dtype=np.float32) + 0.5
_FIB_PHI = np.arccos(1.0 - 2.0 * _FIB_I / _FIB_N)
_FIB_TH = np.pi * (1.0 + 5.0 ** 0.5) * _FIB_I
_FIB_DIR = np.stack(
    [np.cos(_FIB_TH) * np.sin(_FIB_PHI), np.sin(_FIB_TH) * np.sin(_FIB_PHI), np.cos(_FIB_PHI)],
    axis=1).astype(np.float32)
_RING_I = np.arange(16, dtype=np.float32) / 16.0 * 2.0 * np.pi
_RING = np.stack([np.cos(_RING_I), np.sin(_RING_I), np.zeros_like(_RING_I)], axis=1).astype(np.float32)
_RING2_I = np.arange(16, dtype=np.float32) / 16.0 * 2.0 * np.pi
_RING2 = np.stack([0.6 * np.cos(_RING2_I), 0.6 * np.sin(_RING2_I),
                   np.zeros_like(_RING2_I)], axis=1).astype(np.float32)


def build_pointcloud(p: np.ndarray, q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """64x3 point cloud in world coords (x,y in [0,1], z height)."""
    pts = np.zeros((N_POINTS, 3), dtype=np.float32)
    # object: 24 sphere points around q
    pts[0:24, 0:2] = q.astype(np.float32) + 0.045 * _FIB_DIR[:, :2]
    pts[0:24, 2] = 0.03 + 0.02 * _FIB_DIR[:, 2]
    # goal: 16 ring points around g
    pts[24:40, 0:2] = g.astype(np.float32) + 0.05 * _RING[:, :2]
    pts[24:40, 2] = 0.006
    # agent: 16 points around p
    pts[40:56, 0:2] = p.astype(np.float32) + 0.03 * _RING2[:, :2]
    pts[40:56, 2] = 0.045
    # table reference frame: 8 fixed markers at corners/border
    border = np.array([
        [0.05, 0.05], [0.5, 0.05], [0.95, 0.05], [0.05, 0.5],
        [0.95, 0.5], [0.05, 0.95], [0.5, 0.95], [0.95, 0.95],
    ], dtype=np.float32)
    pts[56:64, 0:2] = border
    pts[56:64, 2] = 0.0
    return pts


def normalize_state(state: np.ndarray) -> np.ndarray:
    """Fixed bound normalization to roughly [-1,1] (positions *2-1, dists *2-1)."""
    s = np.asarray(state, dtype=np.float32).copy()
    s[0:6] = s[0:6] * 2.0 - 1.0      # p, q, g in [0,1] -> [-1,1]
    s[6] = s[6] * 2.0 - 1.0          # step/T in [0,1] -> [-1,1]
    s[7:9] = np.clip(s[7:9], 0.0, 1.0) * 2.0 - 1.0   # distances
    return s


def normalize_action(action: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(action, dtype=np.float32) / MAX_STEP, -1.0, 1.0)


def unnormalize_action(normed: np.ndarray) -> np.ndarray:
    return np.asarray(normed, dtype=np.float64) * MAX_STEP


def normalize_pointcloud(pts: np.ndarray) -> np.ndarray:
    out = np.asarray(pts, dtype=np.float32).copy()
    out[..., 0:2] = out[..., 0:2] * 2.0 - 1.0
    out[..., 2] = out[..., 2] * 2.0 - 1.0
    return out


def make_observation(p: np.ndarray, q: np.ndarray, g: np.ndarray, t: int) -> Dict[str, np.ndarray]:
    state = np.array([p[0], p[1], q[0], q[1], g[0], g[1],
                      float(t) / float(EPISODE_STEPS), _norm(p - q), _norm(q - g)],
                     dtype=np.float32)
    return {
        "image": render_image(p, q, g),
        "state": normalize_state(state),
        "pointcloud": normalize_pointcloud(build_pointcloud(p, q, g)),
    }


def is_success(q: np.ndarray, g: np.ndarray) -> bool:
    return _norm(q - g) <= GOAL_TOL


# ---------- rollout ----------
def rollout_expert(seed: int, perturbed: bool = False, record_frames: bool = False,
                   init_state: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                   max_steps: int = EPISODE_STEPS) -> Dict:
    """Expert trajectory from an initial state (or seed)."""
    if init_state is None:
        p, q, g = sample_start(seed, perturbed=perturbed)
        t0 = 0
    else:
        p, q, g = [np.asarray(x, dtype=np.float64).copy() for x in init_state]
        t0 = 0
    obs_list: List[Dict[str, np.ndarray]] = []
    actions: List[np.ndarray] = []
    states_pqg = []
    for t in range(max_steps):
        obs = make_observation(p, q, g, t0 + t)
        a = expert_action(p, q, g)
        obs_list.append(obs)
        actions.append(normalize_action(a))
        states_pqg.append(np.array([p[0], p[1], q[0], q[1], g[0], g[1]], dtype=np.float32))
        p, q = env_step(p, q, a)
    success = is_success(q, g)
    out = {
        "observations": obs_list,
        "actions": np.stack(actions, axis=0).astype(np.float32),
        "success": bool(success),
        "seed": int(seed),
        "perturbed": bool(perturbed),
        "length": max_steps,
        "final_dist": float(_norm(q - g)),
    }
    if record_frames:
        out["frames"] = [render_image(*[np.array([s[2 * k], s[2 * k + 1]]) for k in range(3)])
                         for s in states_pqg]
        out["final_qg"] = (q, g)
    return out


def rollout_policy(policy_fn, seed: int, perturbed: bool = False,
                   record_frames: bool = False, horizon: int = 4) -> Dict:
    """Closed-loop rollout with action-chunk replanning every `horizon` steps.

    `policy_fn(obs_batch_dict, mask) -> action_chunk (H,2) raw normalized actions`
    """
    p, q, g = sample_start(seed, perturbed=perturbed)
    p0, q0, g0 = p.copy(), q.copy(), g.copy()
    obs_list: List[Dict[str, np.ndarray]] = []
    actions_taken: List[np.ndarray] = []
    states_visited: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    frames = []
    chunk = None
    for t in range(EPISODE_STEPS):
        obs = make_observation(p, q, g, t)
        obs_list.append(obs)
        states_visited.append((p.copy(), q.copy(), g.copy(), t))
        if record_frames:
            frames.append(render_image(p, q, g))
        if t % horizon == 0:
            chunk = policy_fn(obs, t)
        a_norm = np.asarray(chunk[t % horizon], dtype=np.float64)
        a = unnormalize_action(a_norm)
        actions_taken.append(a_norm.astype(np.float32))
        p, q = env_step(p, q, a)
    success = is_success(q, g)
    out = {
        "observations": obs_list,
        "actions": np.stack(actions_taken, axis=0).astype(np.float32),
        "success": bool(success),
        "seed": int(seed),
        "perturbed": bool(perturbed),
        "length": EPISODE_STEPS,
        "final_dist": float(_norm(q - g)),
        "states_visited": states_visited,
        "initial_state": (p0, q0, g0),
    }
    if record_frames:
        out["frames"] = frames
        out["final_qg"] = (q, g)
    return out


def rollout_expert_from_state(p: np.ndarray, q: np.ndarray, g: np.ndarray,
                              t_start: int, steps: int) -> Dict:
    """Expert corrective trajectory from an arbitrary visited state (DAgger)."""
    p = np.asarray(p, dtype=np.float64).copy()
    q = np.asarray(q, dtype=np.float64).copy()
    g = np.asarray(g, dtype=np.float64).copy()
    obs_list: List[Dict[str, np.ndarray]] = []
    actions: List[np.ndarray] = []
    for k in range(steps):
        obs = make_observation(p, q, g, t_start + k)
        a = expert_action(p, q, g)
        obs_list.append(obs)
        actions.append(normalize_action(a))
        p, q = env_step(p, q, a)
    return {
        "observations": obs_list,
        "actions": np.stack(actions, axis=0).astype(np.float32),
        "success": bool(is_success(q, g)),
        "length": steps,
        "t_start": int(t_start),
        "final_dist": float(_norm(q - g)),
    }


def perturbed_initial_from_rollout(obs: Dict[str, np.ndarray], t_abs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Not used directly; state recovery is tracked by callers."""
    raise NotImplementedError
