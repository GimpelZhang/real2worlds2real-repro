"""Hermetic fast contract tests for A3-3 (no network, no GPU, no /mnt assets)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bodex_curobo import bodex_bilevel as bl  # noqa: E402
from bodex_curobo import enpire_contract as ec  # noqa: E402


def _tiny_hand_spec():
    # A minimal hand: base link with 5 contact spheres attached to one rotating
    # link plus a couple of non-contact spheres; enough to exercise FK,
    # collision/self-collision geometry, QP constraints and the optimizer loop.
    joint = bl.JointSpec(
        name="j0",
        parent="base",
        child="tip",
        origin_xyz=np.zeros(3),
        origin_rpy=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        lower=-1.5,
        upper=1.5,
    )
    spheres = []
    contacts = []
    # five contact spheres arranged around the palm-front region (z forward)
    positions = [
        [0.04, 0.0, 0.10],
        [0.02, 0.0, 0.11],
        [0.0, 0.0, 0.11],
        [-0.02, 0.0, 0.11],
        [-0.04, 0.0, 0.10],
    ]
    for i, p in enumerate(positions):
        spheres.append(
            bl.SphereSpec(
                link="tip",
                center_local=np.array(p, dtype=np.float64),
                radius=0.0075,
                name=f"tip/{i}",
            )
        )
        contacts.append(i)
    spheres.append(bl.SphereSpec("tip", np.array([0.0, 0.03, 0.05]), 0.01, "tip/5"))
    spheres.append(bl.SphereSpec("base", np.array([0.0, 0.0, 0.0]), 0.02, "base/0"))
    return bl.HandSpec(
        root_link="base",
        joint_names=["j0"],
        joints={"j0": joint},
        link_order=["base", "tip"],
        spheres=spheres,
        contact_indices=contacts,
        contact_names=[f"tip/{i}" for i in contacts],
        contact_sphere_radius=np.full(5, 0.0075),
        lower=np.array([-1.5]),
        upper=np.array([1.5]),
        q_config=np.zeros(1),
        self_collision_pairs=[],
        self_collision_dist=np.zeros(0),
        task_dict={"f": [0, 0, 1], "p": [0, 0, 0], "t": [0, 0, 0], "gamma": 180},
        miu_coef=[0.1, 0.0],
        k_lower=0.2,
        pressure_constraints=[([0, 1, 2, 3, 4], 1.0), ([0, 1, 2], 0.4), ([4], 0.5)],
        grasp_threshold=0.001,
        distance_threshold=0.01,
        opt_progress=[0.0, 0.6, 0.8],
        contact_distance_schedule=[0.01, 0.01, 0.0],
        seeder_cfg={
            "jitter_angle": [[-180, -15, -15], [180, 15, 15]],
            "jitter_dist": [[0.0, -0.03, -0.03], [0.03, 0.03, 0.03]],
            "q": [0.0],
        },
        object_radius=0.04,
    )


def test_bodex_target_wrenches_six_axes():
    spec = _tiny_hand_spec()
    w = bl.bodex_target_wrenches(spec, torch.device("cpu"))
    assert w.shape == (6, 6)
    # gamma=180 with f=[0,0,1] gives +-z, +-y, +-x unit forces, zero torque.
    dirs = w[:, :3].numpy()
    for d in dirs:
        assert abs(np.linalg.norm(d) - 1.0) < 1e-5
    assert np.allclose(w[:, 3:].numpy(), 0.0)
    for axis in range(3):
        assert any(d[axis] > 0.99 for d in dirs)
        assert any(d[axis] < -0.99 for d in dirs)


def test_bodex_qp_constraints_and_ideal_force_closure():
    spec = _tiny_hand_spec()
    A, l, u = bl.build_qp_constraint_matrix(spec, torch.device("cpu"))
    assert A.shape[1] == 3 * 5 + 1
    # friction rows + pressure bounds + k + pressure subset rows
    assert A.shape[0] == (8 + 1) * 5 + 1 + 3
    assert np.all(np.isfinite(u))
    # Ideal contact directions on the sphere: force closure should solve to ~0.
    dirs = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.9428, 0.0, -0.3333],
            [-0.4714, 0.8165, -0.3333],
            [-0.4714, -0.8165, -0.3333],
            [0.0, 0.0, -1.0],
        ]
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    normals = -dirs
    axis0, axis1, axis2 = bl._utils_1axis_to_3axes(torch.tensor(normals, dtype=torch.float32)[None])
    rel = torch.tensor(dirs / 2.0, dtype=torch.float32)[None]
    w0 = torch.cat([axis0, torch.cross(rel, axis0, dim=-1)], dim=-1)
    w1 = torch.cat([axis1, torch.cross(rel, axis1, dim=-1)], dim=-1)
    w2 = torch.cat([axis2, torch.cross(rel, axis2, dim=-1)], dim=-1)
    G = torch.stack([w0, w1, w2], dim=-2).reshape(1, 15, 6).transpose(-1, -2).numpy()
    w = bl.bodex_target_wrenches(spec, torch.device("cpu")).numpy()
    xs, en, er, names = bl.solve_qp_forces_batch(spec, G.astype(np.float64), w.astype(np.float64))
    assert float(er.max()) < 1e-3


def test_bodex_fk_and_optimizer_contract_small():
    spec = _tiny_hand_spec()
    kin = bl.HandKinematics(spec, torch.device("cpu"))
    q = torch.zeros((1, 1))
    R = torch.eye(3).unsqueeze(0)
    t = torch.tensor([[-0.02, 0.0, -0.11]])
    pts, _ = kin.forward(q, R, t)
    assert pts.shape == (1, 7, 3)
    cfg = bl.GraspOptimizationConfig(
        num_seeds=2,
        total_steps=20,
        inner_block=4,
        outer_block=2,
        device="cpu",
        seed=0,
    )
    res = bl.optimize_bodex_grasps(spec, bl.ObjectSpec(radius=0.04), cfg)
    for key in ("feasible_grasps", "num_seeds", "seeds", "runtime_s", "optimizer", "criteria", "geometry"):
        assert key in res
    assert res["num_seeds"] == 2
    assert len(res["seeds"]) == 2
    assert res["object"]["radius"] == 0.04
    assert "grasp_error" in res["seeds"][0]
    assert "dist_error" in res["seeds"][0]


def _write_enpire_fixture(root: Path, heading_ok: bool = True):
    enpire = root / "ENPIRE"
    upstream = root / "upstream"
    (enpire / "enpire/policy").mkdir(parents=True)
    instruction = """# ENPIRE Auto-Research Contract

## Required loop
1. Record one falsifiable hypothesis.
2. Make the smallest policy-side change needed to test it.
3. Run the configured unit tests and offline evaluation first.
4. Run only the approved number of real-world trials.
5. Inspect `result.json`, events, metrics, and video evidence.
6. Keep the change only when it passes the configured success and regression gates.

## Real-world sequencing
Preserve this order.

## Safety and integrity
Never read privileged simulator state from policy code.
Never redefine success inside the policy.
Preserve failed trials; they are part of the experiment record.

## Experiment record
Each iteration must retain the hypothesis, diff, source commit, resolved public configuration,
data/checkpoint references, trial budget, results, and decision. Credentials are always redacted.
"""
    if not heading_ok:
        instruction = instruction.replace("## Required loop", "## Missing heading")
    inst_path = enpire / "enpire/policy/autoresearch_instruction.md"
    inst_path.write_text(instruction, encoding="utf-8")
    tools_cfg = upstream / "policy_development/configs/station/tools"
    tools_cfg.mkdir(parents=True)
    (upstream / "policy_development/docs").mkdir(parents=True)
    (upstream / "policy_development/tools").mkdir(parents=True)
    manifest = {
        "schema": "astra_station_tool_v1",
        "id": "research_session",
        "family": "rl",
        "cap_key": "research_session",
        "description": "Auto-research session (ENPIRE contract).",
        "arguments": {
            "type": "object",
            "required": ["name", "brief"],
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string"},
                "brief": {"type": "string"},
                "candidates": {"type": "array"},
                "train_episodes": {"type": "integer"},
                "evaluations": {"type": "integer"},
                "hours": {"type": "number"},
            },
        },
        "costs": {"all": "one session"},
        "adapter": {
            "argv": ["/usr/bin/python3", "{repo}/policy_development/tools/research_session.py",
                     "--binding", "{binding}", "--request", "{request}", "--result", "{result}"],
            "timeout_seconds": 32400,
        },
        "status": "ready",
        "requires_files": [
            "{station_root}/third_party/ENPIRE/enpire/policy/autoresearch_instruction.md"
        ],
    }
    (tools_cfg / "research_session.json").write_text(json.dumps(manifest), encoding="utf-8")
    (upstream / "policy_development/docs/station_harness.md").write_text(
        "| Tool | Family | Interfaces | What it does |\n"
        "|---|---|---|---|\n"
        "| `research_session` | rl | all | A confined auto-research session (ENPIRE contract): RL on the station. |\n"
        "`research_session` hands the session the ENPIRE baseline's own instruction file: put a checkout of "
        "ENPIRE at `<station root>/third_party/ENPIRE` (the tool needs "
        "`enpire/policy/autoresearch_instruction.md`); without it the tool is listed as unavailable.\n",
        encoding="utf-8",
    )
    (upstream / "policy_development/tools/research_session.py").write_text(
        "import argparse\n"
        "ap = argparse.ArgumentParser(prog='research_session.py')\n"
        "ap.add_argument('--binding', required=True)\n"
        "ap.add_argument('--request', required=True)\n"
        "ap.add_argument('--result', required=True)\n"
        "ap.parse_args()\n",
        encoding="utf-8",
    )
    # minimal upstream astra_station.catalog stub for the listing check
    cat_dir = upstream / "policy_development/src/astra_station"
    cat_dir.mkdir(parents=True)
    (cat_dir / "__init__.py").write_text("", encoding="utf-8")
    (cat_dir / "catalog.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "def load(tools_dir, repo, site_cfg):\n"
        "    out = {}\n"
        "    for p in sorted(Path(tools_dir).glob('*.json')):\n"
        "        m = json.loads(p.read_text())\n"
        "        missing = [f for f in m.get('requires_files', []) if not Path(f.replace('{station_root}', site_cfg['station_root'])).is_file()]\n"
        "        if missing and m['status'] == 'ready':\n"
        "            m = {**m, 'status': 'unavailable'}\n"
        "        out[m['id']] = {'manifest': m, 'argv': m['adapter']['argv']}\n"
        "    return out\n"
        "def menu(tools):\n"
        "    return [{'tool': k, 'family': v['manifest']['family']} for k, v in tools.items() if v['manifest']['status'] == 'ready']\n",
        encoding="utf-8",
    )
    return enpire, upstream, inst_path


def test_enpire_preflight_positive_fixture(tmp_path):
    enpire, upstream, inst = _write_enpire_fixture(tmp_path)
    res = ec.run_enpire_preflight(enpire, upstream, tmp_path / "station_root", tmp_path / "run")
    assert res["checks"]["enpire_instruction_present"] is True
    assert res["checks"]["research_session_preflight_ok"] is True
    assert res["checks"]["station_tool_listed"] is True
    assert res["enpire_instruction"]["sha256"] == hashlib.sha256(inst.read_bytes()).hexdigest()
    assert res["real_robot_invoked"] is False
    assert res["fake_robot_output_produced"] is False
    assert res["station_root_instruction_sha_match"] is True


def test_enpire_preflight_negative_missing_heading(tmp_path):
    enpire, upstream, _ = _write_enpire_fixture(tmp_path, heading_ok=False)
    res = ec.run_enpire_preflight(enpire, upstream, tmp_path / "station_root", tmp_path / "run")
    assert res["checks"]["enpire_instruction_present"] is True
    assert res["checks"]["research_session_preflight_ok"] is False
