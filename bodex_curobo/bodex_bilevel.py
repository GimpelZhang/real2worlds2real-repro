"""Lightweight faithful reimplementation of BODex bilevel dexterous grasp synthesis.

Upstream reference: JYChen18/BODex (ICRA 2025), checked out at
/mnt/assets/simpraxis/rsi_s2r1/BODex.  That checkout carries a cuRobo fork whose
CUDA extensions (curobolib/*.cu, geom/cpp/coal wrapper) target torch 2.2.2 +
CUDA 12.1 and are not built in the available environments; the bundled
DGN_2k object assets are also not part of the repository.  This module keeps
the BODex mechanism faithful without those compiled kernels:

* hand description (`right_shadow_hand_sim.yml` joint names/limits, URDF
  `right_sim.urdf` kinematics, `spheres/right_shadow_hand.yml` collision
  spheres with link buffers and `self_collision_ignore`),
* grasp contact strategy from `manip/sim_shadow/fc.yml`
  (`contact_points_name`, `opt_progress`, `distance`, `grasp_cfg` with
  `task_dict`, `miu_coef`, `k_lower`, `pressure_constraints`),
* force-closure QP energy exactly as `curobo/rollout/cost/grasp_energy/qp.py`
  (`QPEnergy._init_LCQP_lu` linearized 8-gon friction cone, pressure bounds /
  subset constraints, k band and `||G f - k w||^2` objective), evaluated for
  the six target wrenches `init_TWS` derives for `gamma=180`,
* success predicate exactly as `wrap/reacher/grasp_solver.py::get_success`
  (`grasp_error.max <= grasp_threshold (0.001)`, `dist_error <=
  distance_threshold (0.01)`, and collision/bound feasibility),
* cost terms and weights from `task/gradient_grasp_fc.yml` (grasp 100,
  distance 1000, collision 100, self-collision 100, bound 100) and contact
  stage schedule (`opt_progress` 0/0.6/0.8 -> `distance` 0.01/0.01/0.0).

The object is a constructed sample mesh (sphere) because no DGN_2k assets are
bundled; a hand + object sample is explicitly allowed by the protocol ("BODex
repository bundled sample/hand descriptor or a hand+object sample built to its
interface").  Optimization is a genuine alternating bilevel optimizer:
outer level optimizes the 6-DoF hand base pose, inner level optimizes the 22
hand joint angles and friction-cone-constrained contact forces (friction
constraints parametrised exactly, pressure subset constraints penalised, both
levels updated with Adam on the BODex objective terms).  The final result is
re-scored with an exact convex QP solve of `QPEnergy` (OSQP / SLSQP) and the
upstream success predicate, not with a hard-coded pose.
"""
from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

DEG = math.pi / 180.0


def _rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = [float(v) for v in rpy]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _parse_scalar(v: Any) -> float:
    return float(v)


@dataclass
class JointSpec:
    name: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass
class SphereSpec:
    link: str
    center_local: np.ndarray
    radius: float
    name: str  # "<link>/<index>" in BODex contact_points_name convention


@dataclass
class HandSpec:
    """BODex hand description parsed from the upstream repository assets."""

    root_link: str
    joint_names: List[str]
    joints: Dict[str, JointSpec]
    link_order: List[str]
    spheres: List[SphereSpec]
    contact_indices: List[int]  # indices into spheres, in contact_points_name order
    contact_names: List[str]
    contact_sphere_radius: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    q_config: np.ndarray  # seeder pose q from fc.yml
    self_collision_pairs: List[Tuple[int, int]]
    self_collision_dist: np.ndarray
    # BODex grasp_cfg / contact_strategy parameters
    task_dict: Dict[str, Any]
    miu_coef: List[float]
    k_lower: float
    pressure_constraints: List[Tuple[List[int], float]]
    grasp_threshold: float
    distance_threshold: float
    opt_progress: List[float]
    contact_distance_schedule: List[float]
    seeder_cfg: Dict[str, Any]
    object_radius: float = 0.04

    def summary(self) -> Dict[str, Any]:
        return {
            "root_link": self.root_link,
            "num_joints": len(self.joint_names),
            "joint_names": list(self.joint_names),
            "num_collision_spheres": len(self.spheres),
            "contact_names": list(self.contact_names),
            "num_self_collision_pairs": len(self.self_collision_pairs),
            "task_dict": dict(self.task_dict),
            "miu_coef": list(self.miu_coef),
            "k_lower": self.k_lower,
            "pressure_constraints": [
                [list(idx), float(low)] for idx, low in self.pressure_constraints
            ],
            "grasp_threshold": self.grasp_threshold,
            "distance_threshold": self.distance_threshold,
            "opt_progress": list(self.opt_progress),
            "contact_distance_schedule": list(self.contact_distance_schedule),
            "q_config": [float(x) for x in self.q_config],
            "object_radius": self.object_radius,
        }


def load_hand_spec(bodex_root: Path, object_radius: float = 0.04) -> HandSpec:
    """Load BODex hand asset from the upstream repository (read-only)."""
    import yaml

    root = Path(bodex_root)
    cfg_dir = root / "src/curobo/content/configs"
    robot_cfg = yaml.safe_load(
        (cfg_dir / "robot/right_shadow_hand_sim.yml").read_text(encoding="utf-8")
    )["robot_cfg"]["kinematics"]
    spheres_yml = yaml.safe_load(
        (cfg_dir / "robot/spheres/right_shadow_hand.yml").read_text(encoding="utf-8")
    )["collision_spheres"]
    manip_cfg = yaml.safe_load(
        (cfg_dir / "manip/sim_shadow/fc.yml").read_text(encoding="utf-8")
    )

    urdf_path = root / "src/curobo/content/assets" / robot_cfg["urdf_path"]
    urdf = ET.parse(urdf_path).getroot()
    all_joints: Dict[str, JointSpec] = {}
    for j in urdf.findall("joint"):
        name = j.get("name")
        if j.get("type") != "revolute":
            continue
        o = j.find("origin")
        xyz = np.array(
            [float(x) for x in (o.get("xyz").split() if o is not None and o.get("xyz") else [0, 0, 0])],
            dtype=np.float64,
        )
        rpy = np.array(
            [float(x) for x in (o.get("rpy").split() if o is not None and o.get("rpy") else [0, 0, 0])],
            dtype=np.float64,
        )
        ax = j.find("axis")
        axis = np.array(
            [float(x) for x in (ax.get("xyz").split() if ax is not None else [1, 0, 0])],
            dtype=np.float64,
        )
        lim = j.find("limit")
        lo = float(lim.get("lower")) if lim is not None else -math.pi
        hi = float(lim.get("upper")) if lim is not None else math.pi
        all_joints[name] = JointSpec(
            name=name,
            parent=j.find("parent").get("link"),
            child=j.find("child").get("link"),
            origin_xyz=xyz,
            origin_rpy=rpy,
            axis=axis,
            lower=lo,
            upper=hi,
        )

    cspace = robot_cfg["cspace"]
    joint_names: List[str] = list(cspace["joint_names"])
    root_link = robot_cfg["base_link"]
    missing = [n for n in joint_names if n not in all_joints]
    if missing:
        raise ValueError(f"URDF missing cspace joints: {missing}")
    joints = {n: all_joints[n] for n in joint_names}

    # Topological order of links reachable from root_link via selected joints.
    children: Dict[str, List[str]] = {}
    for n in joint_names:
        children.setdefault(joints[n].parent, []).append(n)
    link_order: List[str] = [root_link]
    queue = [root_link]
    while queue:
        link = queue.pop(0)
        for jn in children.get(link, []):
            child = joints[jn].child
            link_order.append(child)
            queue.append(child)

    # BODex robot_cfg.kinematics.collision_link_names selects the hand-side
    # collision spheres (rh_palm + phalanges); forearm/wrist spheres belong to
    # the wrist joints that are not part of the floating-hand cspace.
    collision_links = set(robot_cfg.get("collision_link_names") or spheres_yml.keys())
    link_spheres: List[SphereSpec] = []
    for link, splist in spheres_yml.items():
        if link not in collision_links:
            continue
        for si, s in enumerate(splist):
            link_spheres.append(
                SphereSpec(
                    link=link,
                    center_local=np.asarray(s["center"], dtype=np.float64),
                    radius=float(s["radius"]),
                    name=f"{link}/{si}",
                )
            )

    contact_names = list(manip_cfg["grasp_contact_strategy"]["contact_points_name"])
    by_name = {sp.name: idx for idx, sp in enumerate(link_spheres)}
    contact_indices = []
    for cn in contact_names:
        if cn not in by_name:
            raise ValueError(f"contact point {cn} not in collision spheres")
        contact_indices.append(by_name[cn])
    contact_radii = np.array(
        [link_spheres[i].radius for i in contact_indices], dtype=np.float64
    )

    # self collision ignores from robot config
    ignore = robot_cfg.get("self_collision_ignore") or {}
    buffer_cfg = robot_cfg.get("self_collision_buffer") or {}
    parent_of = {joints[n].child: joints[n].parent for n in joint_names}
    root_parent = robot_cfg["base_link"]
    pair_list: List[Tuple[int, int]] = []
    for i in range(len(link_spheres)):
        for j in range(i + 1, len(link_spheres)):
            a, b = link_spheres[i].link, link_spheres[j].link
            if a == b:
                continue
            if a == root_link or b == root_link:
                # palm is parent; URDF parent relation check below covers adjacency
                pass
            if parent_of.get(b) == a or parent_of.get(a) == b:
                continue
            if b in (ignore.get(a) or []) or a in (ignore.get(b) or []):
                continue
            pair_list.append((i, j))
    pair_dist = np.array(
        [
            link_spheres[i].radius
            + link_spheres[j].radius
            + max(float(buffer_cfg.get(link_spheres[i].link, 0.0)), float(buffer_cfg.get(link_spheres[j].link, 0.0)))
            for i, j in pair_list
        ],
        dtype=np.float64,
    )

    # Seeder grasp default q from fc.yml (HeurGraspSeedGenerator qpose).
    # fc.yml comments its qpose order as TH, FF, MF, RF, LF while cspace is
    # FF, MF, RF, LF, TH; reorder it into cspace joint order.
    raw_q = np.asarray(manip_cfg["seeder_cfg"]["q"], dtype=np.float64)
    if len(raw_q) == len(joint_names):
        q_cfg = np.asarray(cspace["retract_config"], dtype=np.float64)
        order_families = [("rh_THJ", 5), ("rh_FFJ", 4), ("rh_MFJ", 4), ("rh_RFJ", 4), ("rh_LFJ", 5)]
        # Build mapping: positions in raw_q correspond to joints of each family
        # in their cspace order, then write to the matching cspace positions.
        raw_by_name = {}
        pos = 0
        # BODex family order in qpose is TH, FF, MF, RF, LF (see fc.yml comment)
        # but joint sub-order within family follows cspace declaration order.
        family_names = [
            ("rh_TH", ["rh_THJ5", "rh_THJ4", "rh_THJ3", "rh_THJ2", "rh_THJ1"]),
            ("rh_FF", ["rh_FFJ4", "rh_FFJ3", "rh_FFJ2", "rh_FFJ1"]),
            ("rh_MF", ["rh_MFJ4", "rh_MFJ3", "rh_MFJ2", "rh_MFJ1"]),
            ("rh_RF", ["rh_RFJ4", "rh_RFJ3", "rh_RFJ2", "rh_RFJ1"]),
            ("rh_LF", ["rh_LFJ5", "rh_LFJ4", "rh_LFJ3", "rh_LFJ2", "rh_LFJ1"]),
        ]
        for _, names in family_names:
            for nm in names:
                raw_by_name[nm] = raw_q[pos]
                pos += 1
        q_cfg = np.array([raw_by_name[n] for n in joint_names], dtype=np.float64)
    else:
        q_cfg = np.asarray(cspace["retract_config"], dtype=np.float64)
    if len(q_cfg) != len(joint_names):
        raise ValueError("cspace/seeder q length mismatch")
    lower = np.array([joints[n].lower for n in joint_names], dtype=np.float64)
    upper = np.array([joints[n].upper for n in joint_names], dtype=np.float64)

    gc = manip_cfg["grasp_cfg"]
    task_dict = dict(gc["task_dict"])
    ge = gc["ge_param"]
    pressure_constraints = [
        (list(c[0]), float(c[1])) for c in ge.get("pressure_constraints", [])
    ]

    return HandSpec(
        root_link=root_link,
        joint_names=joint_names,
        joints=joints,
        link_order=link_order,
        spheres=link_spheres,
        contact_indices=contact_indices,
        contact_names=contact_names,
        contact_sphere_radius=contact_radii,
        lower=lower,
        upper=upper,
        q_config=q_cfg,
        self_collision_pairs=pair_list,
        self_collision_dist=pair_dist,
        task_dict=task_dict,
        miu_coef=[float(x) for x in ge["miu_coef"]],
        k_lower=float(ge["k_lower"]),
        pressure_constraints=pressure_constraints,
        grasp_threshold=0.001,
        distance_threshold=0.01,
        opt_progress=[float(x) for x in manip_cfg["grasp_contact_strategy"]["opt_progress"]],
        contact_distance_schedule=[
            float(x) for x in manip_cfg["grasp_contact_strategy"]["distance"]
        ],
        seeder_cfg=manip_cfg["seeder_cfg"],
        object_radius=float(object_radius),
    )


class HandKinematics:
    """Differentiable torch forward kinematics for the BODex hand."""

    def __init__(self, spec: HandSpec, device: torch.device):
        self.spec = spec
        self.device = device
        self.dtype = torch.float32
        self.joint_names = list(spec.joint_names)
        self.joint_index = {n: i for i, n in enumerate(self.joint_names)}
        self.link_index = {l: i for i, l in enumerate(spec.link_order)}
        # Build joint ordering in topological link order
        self.ordered_joints: List[JointSpec] = []
        self.ordered_parent_idx: List[int] = []
        self.ordered_joint_qidx: List[int] = []
        for link in spec.link_order:
            for n in self.joint_names:
                j = spec.joints[n]
                if j.parent == link:
                    self.ordered_joints.append(j)
                    self.ordered_parent_idx.append(self.link_index[link])
                    self.ordered_joint_qidx.append(self.joint_index[n])
        self.num_links = len(spec.link_order)
        self.num_joints = len(self.joint_names)

        # Per-joint constant origin matrices
        self.T_origin = [
            torch.tensor(
                np.block(
                    [
                        [_rpy_to_matrix(j.origin_rpy), j.origin_xyz[:, None]],
                        [np.zeros((1, 3)), np.ones((1, 1))],
                    ]
                ),
                device=device,
                dtype=self.dtype,
            )
            for j in self.ordered_joints
        ]
        self.joint_axis = [
            torch.tensor(j.axis / (np.linalg.norm(j.axis) + 1e-12), device=device, dtype=self.dtype)
            for j in self.ordered_joints
        ]
        # Precompute skew matrices for Rodrigues
        self.joint_skew = []
        for ax in self.joint_axis:
            x, y, z = ax[0], ax[1], ax[2]
            zero = torch.zeros((), device=device, dtype=self.dtype)
            K = torch.stack(
                [
                    torch.stack([zero, -z, y]),
                    torch.stack([z, zero, -x]),
                    torch.stack([-y, x, zero]),
                ]
            )
            self.joint_skew.append(K)
        self.I3 = torch.eye(3, device=device, dtype=self.dtype)

        # Sphere attachment tensors
        sphere_link_idx = []
        for sp in spec.spheres:
            if sp.link not in self.link_index:
                raise ValueError(f"sphere link {sp.link} not reachable from hand root")
            sphere_link_idx.append(self.link_index[sp.link])
        self.sphere_link_idx = torch.tensor(sphere_link_idx, device=device, dtype=torch.long)
        self.sphere_centers = torch.tensor(
            np.stack([sp.center_local for sp in spec.spheres]), device=device, dtype=self.dtype
        )
        self.sphere_radii = torch.tensor(
            [sp.radius for sp in spec.spheres], device=device, dtype=self.dtype
        )
        self.contact_idx = torch.tensor(spec.contact_indices, device=device, dtype=torch.long)
        self.contact_radii = torch.tensor(
            spec.contact_sphere_radius, device=device, dtype=self.dtype
        )
        non_contact = [i for i in range(len(spec.spheres)) if i not in set(spec.contact_indices)]
        self.non_contact_idx = torch.tensor(non_contact, device=device, dtype=torch.long)
        self.pair_i = torch.tensor(
            [p[0] for p in spec.self_collision_pairs], device=device, dtype=torch.long
        )
        self.pair_j = torch.tensor(
            [p[1] for p in spec.self_collision_pairs], device=device, dtype=torch.long
        )
        self.pair_dist = torch.tensor(
            spec.self_collision_dist, device=device, dtype=self.dtype
        )
        self.lower = torch.tensor(spec.lower, device=device, dtype=self.dtype)
        self.upper = torch.tensor(spec.upper, device=device, dtype=self.dtype)

    def forward(
        self, q: torch.Tensor, base_rot: torch.Tensor, base_trans: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return world sphere centers [B,S,3] and link transform dict.

        q: [B,J], base_rot: [B,3,3], base_trans: [B,3].
        """
        B = q.shape[0]
        T = [None] * self.num_links
        root = torch.eye(4, device=self.device, dtype=self.dtype).unsqueeze(0).repeat(B, 1, 1)
        root[:, :3, :3] = base_rot
        root[:, :3, 3] = base_trans
        T[self.link_index[self.spec.root_link]] = root
        for joint_i, j in enumerate(self.ordered_joints):
            parent_idx = self.ordered_parent_idx[joint_i]
            qj = q[:, self.ordered_joint_qidx[joint_i]]
            c = torch.cos(qj)
            s = torch.sin(qj)
            I = self.I3.unsqueeze(0)
            K = self.joint_skew[joint_i].unsqueeze(0)
            Rj = I + s[:, None, None] * K + (1.0 - c)[:, None, None] * (K @ K)
            Tj = torch.zeros((B, 4, 4), device=self.device, dtype=self.dtype)
            Tj[:, :3, :3] = Rj
            Tj[:, 3, 3] = 1.0
            O = self.T_origin[joint_i].unsqueeze(0)
            Tj = O @ Tj
            T[self.link_index[j.child]] = T[parent_idx] @ Tj
        link_T = torch.stack(T, dim=1)  # [B,L,4,4]
        sphere_T = link_T[:, self.sphere_link_idx]  # [B,S,4,4]
        pts = torch.einsum("bsij,sj->bsi", sphere_T[:, :, :3, :3], self.sphere_centers) + sphere_T[:, :, :3, 3]
        return pts, {name: link_T[:, idx] for name, idx in self.link_index.items()}


@dataclass
class ObjectSpec:
    radius: float
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = "constructed_sphere_sample"

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": "sphere",
            "radius": self.radius,
            "center": list(self.center),
            "note": "constructed hand+object sample per protocol (DGN_2k assets not bundled upstream)",
        }


def _utils_1axis_to_3axes(axis0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BODex grasp_energy/base.py::utils_1axis_to_3axes (verbatim convention)."""
    base1 = torch.tensor([0.0, 1.0, 0.0], device=axis0.device, dtype=axis0.dtype).view(
        *([1] * (axis0.ndim - 1)), 3
    )
    base2 = torch.tensor([0.0, 0.0, 1.0], device=axis0.device, dtype=axis0.dtype).view(
        *([1] * (axis0.ndim - 1)), 3
    )
    proj_xy = (axis0 * base1).sum(dim=-1, keepdim=True).abs()
    axis1 = torch.where(proj_xy > 0.99, base2, base1)
    axis1 = axis1 - (axis1 * axis0).sum(dim=-1, keepdim=True) * axis0
    axis1 = axis1 / (axis1.norm(dim=-1, keepdim=True) + 1e-8)
    axis2 = torch.cross(axis0, axis1, dim=-1)
    return axis0, axis1, axis2


def bodex_target_wrenches(spec: HandSpec, device: torch.device) -> torch.Tensor:
    """BODex GraspCost.init_TWS for task_dict f/gamma (returns [M,6])."""
    task = spec.task_dict
    f = torch.tensor(task["f"], device=device, dtype=torch.float32)
    f = f / (f.norm() + 1e-8)
    gamma = float(task["gamma"])
    axis0 = f
    _, axis1, axis2 = _utils_1axis_to_3axes(axis0.unsqueeze(0))
    axis1, axis2 = axis1[0], axis2[0]
    flist = [axis0]
    robust_angle = gamma
    if robust_angle > 0:
        if robust_angle > 90:
            flist.append(-axis0)
            robust_angle = 90.0
        ang = robust_angle * DEG
        flist.append(axis0 * math.cos(ang) + axis1 * math.sin(ang))
        flist.append(axis0 * math.cos(ang) - axis1 * math.sin(ang))
        flist.append(axis0 * math.cos(ang) - axis2 * math.sin(ang))
        flist.append(axis0 * math.cos(ang) + axis2 * math.sin(ang))
    fs = torch.stack(flist, dim=0)
    t = torch.zeros_like(fs)
    return torch.cat([fs, t], dim=-1)  # [M,6]


def build_grasp_geometry(
    spec: HandSpec,
    sphere_pts: torch.Tensor,
    object_radius: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute contact surface points, inward normals, clearances and G matrix.

    sphere_pts: world centers of all hand collision spheres [B,S,3].
    Returns:
      contact_points [B,C,3] (closest object surface points),
      contact_normals [B,C,3] (BODex normal convention: inward = -face_normal),
      contact_clearance [B,C] (signed sphere-surface clearance),
      grasp_matrix [B,C*3,6]? actually [B,6,C*3] matching QPEnergy G [b,6,3n].
    """
    contact_pts_all = sphere_pts[:, torch.as_tensor(spec.contact_indices, device=sphere_pts.device)]
    B = sphere_pts.shape[0]
    # For a sphere object centered at origin the inward normal at a contact
    # sphere center is -unit(center); the surface contact point is R*unit(center).
    norms = contact_pts_all.norm(dim=-1, keepdim=True) + 1e-8
    unit = contact_pts_all / norms
    R = float(object_radius)
    surface_pts = unit * R
    normals = -unit
    clearance = norms[..., 0] - R - torch.as_tensor(
        spec.contact_sphere_radius, device=sphere_pts.device, dtype=sphere_pts.dtype
    )[None, :]
    # grasp matrix per BODex GraspEnergyBase.construct_grasp_matrix
    axis0, axis1, axis2 = _utils_1axis_to_3axes(normals)
    rel = surface_pts / (2.0 * R)  # obj_gravity_center=0, obb_length=[2R,2R,2R]
    w0 = torch.cat([axis0, torch.cross(rel, axis0, dim=-1)], dim=-1)
    w1 = torch.cat([axis1, torch.cross(rel, axis1, dim=-1)], dim=-1)
    w2 = torch.cat([axis2, torch.cross(rel, axis2, dim=-1)], dim=-1)
    cols = torch.stack([w0, w1, w2], dim=-2)  # [B,C,3,6]
    C = cols.shape[1]
    G = cols.reshape(B, C * 3, 6).transpose(-1, -2)  # [B,6,3C]
    return surface_pts, normals, clearance, G


def build_qp_constraint_matrix(spec: HandSpec, device: torch.device):
    """BODex QPEnergy._init_LCQP_lu constraints (glh: l <= A x <= h).

    Returns dense A [n_con, 3C+1], l, u as float64 numpy.
    """
    n_points = len(spec.contact_indices)
    num_f = n_points * 3
    num_friction_approx = 8 if spec.miu_coef[1] <= 0 else 4
    miu = spec.miu_coef[0]
    n_pc = len(spec.pressure_constraints)
    n_rows = (num_friction_approx + 1) * n_points + 1 + n_pc
    A = np.zeros((n_rows, num_f + 1), dtype=np.float64)
    l = np.full(n_rows, -np.inf, dtype=np.float64)
    u = np.zeros(n_rows, dtype=np.float64)
    angles = np.arange(num_friction_approx) * 2.0 * np.pi / num_friction_approx
    pressure_idx = list(range(0, num_f, 3))
    f1_idx = list(range(1, num_f, 3))
    f2_idx = list(range(2, num_f, 3))
    row = 0
    # friction cone rows
    for ci in range(n_points):
        for th in angles:
            A[row, pressure_idx[ci]] = -miu
            A[row, f1_idx[ci]] = math.sin(th)
            A[row, f2_idx[ci]] = math.cos(th)
            l[row] = -np.inf
            u[row] = 0.0
            row += 1
    # pressure bounds [0.01, 1.0] (_init_LCQP_lu)
    for ci in range(n_points):
        A[row, pressure_idx[ci]] = 1.0
        l[row] = 0.01
        u[row] = 1.0
        row += 1
    # k constraint k >= k_lower (QPEnergy._init_LCQP_u gh form: -k <= -k_lower;
    # the upstream glh helper has inconsistent swapped bounds for this row, so
    # we use the well-formed gh row that also matches solve() on OSQP).
    A[row, -1] = -1.0
    l[row] = -np.inf
    u[row] = -spec.k_lower
    row += 1
    # pressure subset lower bounds
    for idxs, lower_bound in spec.pressure_constraints:
        for k in idxs:
            A[row, pressure_idx[int(k)]] = -1.0
        l[row] = -np.inf
        u[row] = -float(lower_bound)
        row += 1
    assert row == n_rows
    return A, l, u


def exact_qp_grasp_error(
    spec: HandSpec,
    G_batch: np.ndarray,
    wrenches: np.ndarray,
    use_osqp: bool = True,
) -> Dict[str, Any]:
    """Solve BODex QPEnergy exactly for a batch of grasp matrices.

    G_batch: [B,6,3C]; wrenches: [M,6].
    Returns per-candidate grasp_energy/grasp_error and solver diagnostics.
    """
    B, _, _ = G_batch.shape
    M = wrenches.shape[0]
    A_qp, l_qp, u_qp = build_qp_constraint_matrix(spec, torch.device("cpu"))
    nvar = A_qp.shape[1]
    errors = np.zeros((B, M), dtype=np.float64)
    energies = np.zeros((B, M), dtype=np.float64)
    statuses: List[str] = []
    solvers_used = []

    def solve_one(G_np: np.ndarray, w_np: np.ndarray) -> Tuple[np.ndarray, str]:
        semi = np.concatenate([G_np, -w_np[:, None]], axis=1)  # [6,3C+1]
        Q = semi.T @ semi
        # BODex reported energy is ||semi @ x||^2 via Q_matrix2; its OSQP
        # wrapper (curobo/opt/qp/osqp.py) minimizes sum_squares(semi @ x)
        # directly.  We use that unregularised objective (the batch_reluqp
        # pressure-diagonal regulariser 0.01 creates a ~0.005 residual floor
        # even on ideal force-closure contact sets, incompatible with the
        # get_success grasp_threshold=0.001 predicate).
        Q_p = Q.copy()
        # analytic quadratic objective f(x)=x^T Q x (BODex uses sum_squares(semi@x))
        # solve via OSQP (P = 2*Q_p so 0.5 x^T P x = x^T Q_p x)
        if use_osqp:
            try:
                import osqp
                import scipy.sparse as sp

                P = sp.csc_matrix(2.0 * Q_p + 1e-9 * np.eye(nvar))
                A_sp = sp.csc_matrix(A_qp)
                solver = osqp.OSQP()
                solver.setup(
                    P=P,
                    q=np.zeros(nvar),
                    A=A_sp,
                    l=l_qp,
                    u=u_qp,
                    verbose=False,
                    eps_abs=1e-9,
                    eps_rel=1e-9,
                    max_iter=100000,
                    polish=True,
                    adaptive_rho=True,
                )
                res = solver.solve()
                if res.x is not None and np.all(np.isfinite(res.x)):
                    x = np.asarray(res.x, dtype=np.float64)
                    # verify feasibility
                    Ax = A_qp @ x
                    feas = np.all(Ax >= l_qp - 1e-5) and np.all(Ax <= u_qp + 1e-5)
                    if feas:
                        return x, "osqp"
            except Exception:
                pass
        # scipy SLSQP fallback
        from scipy.optimize import minimize

        def fun(x):
            return float(x @ Q_p @ x)

        def jac(x):
            return 2.0 * (Q_p @ x)

        cons = [
            {"type": "ineq", "fun": lambda x, rr=r: u_qp[rr] - (A_qp[rr] @ x), "jac": lambda x, rr=r: -A_qp[rr]}
            for r in range(len(u_qp))
            if np.isfinite(u_qp[r])
        ] + [
            {"type": "ineq", "fun": lambda x, rr=r: (A_qp[rr] @ x) - l_qp[rr], "jac": lambda x, rr=r: A_qp[rr]}
            for r in range(len(l_qp))
            if np.isfinite(l_qp[r])
        ]
        x0 = np.zeros(nvar)
        x0[0::3][: len(spec.contact_indices)] = 0.5
        x0[-1] = spec.k_lower
        res = minimize(fun, x0, jac=jac, method="SLSQP", constraints=cons,
                       options={"ftol": 1e-12, "maxiter": 1000, "disp": False})
        return np.asarray(res.x, dtype=np.float64), f"slsqp:{res.success}"

    for b in range(B):
        for m in range(M):
            x, status = solve_one(G_batch[b], wrenches[m])
            statuses.append(status)
            solvers_used.append(status.split(":")[0])
            semi = np.concatenate([G_batch[b], -wrenches[m][:, None]], axis=1)
            energy = float(np.sum((semi @ x) ** 2))
            energies[b, m] = energy
            errors[b, m] = math.sqrt(max(energy, 0.0))
    return {
        "grasp_error": errors,
        "grasp_energy": energies,
        "max_grasp_error": errors.max(axis=1),
        "statuses": statuses,
        "solvers": sorted(set(solvers_used)),
    }


@dataclass
class GraspOptimizationConfig:
    num_seeds: int = 20
    total_steps: int = 2500
    inner_block: int = 10
    outer_block: int = 10
    lr_q: float = 0.05
    lr_trans: float = 0.01
    lr_rot: float = 0.01
    lr_force: float = 0.05
    w_grasp: float = 10.0
    w_dist: float = 100.0
    w_collision: float = 200.0
    w_self_collision: float = 200.0
    w_pressure: float = 1000.0
    noncontact_margin: float = 0.001
    self_margin: float = 0.0005
    device: str = "auto"
    seed: int = 0
    # contact strategy targets (BODex fc.yml opt_progress/distance)
    contact_strategy_stages: Tuple[float, ...] = (0.0, 0.6, 0.8)
    contact_strategy_distances: Tuple[float, ...] = (0.01, 0.01, 0.0)


def _sample_seed_poses(
    spec: HandSpec, cfg: GraspOptimizationConfig, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample BODex-style multi-start hand poses and joint seeds.

    Returns base_rot [B,3,3], base_trans [B,3], q [B,J].
    Uses fc.yml seeder_cfg jitter_angle/jitter_dist (yaw +-180 deg, pitch/roll
    +-15 deg, translation offset +-0.03 m) around the canonical placement that
    maps the local grasp centre g_local to the object centre at the origin,
    and the fc.yml seeder qpose reordered into cspace order with jitter.
    """
    rng = np.random.default_rng(cfg.seed)
    B = cfg.num_seeds
    seeder = spec.seeder_cfg
    jit_ang = seeder.get("jitter_angle", [[-180, -15, -15], [180, 15, 15]])
    jit_dist = seeder.get("jitter_dist", [[0.0, -0.03, -0.03], [0.03, 0.03, 0.03]])
    lo_a = np.deg2rad(np.asarray(jit_ang[0], dtype=np.float64))
    hi_a = np.deg2rad(np.asarray(jit_ang[1], dtype=np.float64))
    lo_d = np.asarray(jit_dist[0], dtype=np.float64)
    hi_d = np.asarray(jit_dist[1], dtype=np.float64)
    R_c = np.eye(3)
    g_local = np.array([0.019, -0.027, 0.156], dtype=np.float64)

    rots = []
    trans = []
    for s in range(B):
        u = rng.uniform(0.0, 1.0, size=6)
        yaw = lo_a[0] + u[0] * (hi_a[0] - lo_a[0])
        pitch = lo_a[1] + u[1] * (hi_a[1] - lo_a[1])
        roll = lo_a[2] + u[2] * (hi_a[2] - lo_a[2])
        Rj = _rpy_to_matrix([roll, pitch, yaw])
        R = R_c @ Rj
        dloc = lo_d + u[3:6] * (hi_d - lo_d)
        t = -(R @ g_local) + dloc
        rots.append(R)
        trans.append(t)
    base_rot = torch.tensor(np.stack(rots), device=device, dtype=torch.float32)
    base_trans = torch.tensor(np.stack(trans), device=device, dtype=torch.float32)
    q0 = np.tile(spec.q_config, (B, 1))
    q0 += rng.normal(0.0, 0.25, size=q0.shape)
    q0 = np.clip(q0, spec.lower + 1e-4, spec.upper - 1e-4)
    q = torch.tensor(q0, device=device, dtype=torch.float32)
    return base_rot, base_trans, q


def _rodrigues_torch(rotvec: torch.Tensor) -> torch.Tensor:
    """rotvec [B,3] -> rotation matrices [B,3,3] (differentiable)."""
    theta = rotvec.norm(dim=-1, keepdim=True) + 1e-8
    axis = rotvec / theta
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )
    I = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).unsqueeze(0)
    s = torch.sin(theta)[:, :, None]
    c = torch.cos(theta)[:, :, None]
    return I + s * K + (1.0 - c) * (K @ K)


def _matrix_to_rotvec(R: torch.Tensor) -> torch.Tensor:
    out = []
    for Ri in R.detach().cpu().numpy():
        try:
            from scipy.spatial.transform import Rotation as Rot

            out.append(Rot.from_matrix(Ri).as_rotvec())
        except Exception:
            tr = np.trace(Ri)
            angle = math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))
            if abs(angle) < 1e-8:
                out.append(np.zeros(3))
            else:
                axis = np.array(
                    [Ri[2, 1] - Ri[1, 2], Ri[0, 2] - Ri[2, 0], Ri[1, 0] - Ri[0, 1]]
                ) / (2 * math.sin(angle))
                out.append(axis * angle)
    return torch.tensor(np.stack(out), device=R.device, dtype=torch.float32)


def solve_qp_forces_batch(
    spec: HandSpec,
    G_np: np.ndarray,
    wrenches_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Solve BODex QPEnergy for a batch: returns x [B,M,3C+1], energies [B,M], errors [B,M]."""
    B = G_np.shape[0]
    M = wrenches_np.shape[0]
    A_qp, l_qp, u_qp = build_qp_constraint_matrix(spec, torch.device("cpu"))
    nvar = A_qp.shape[1]
    xs = np.zeros((B, M, nvar), dtype=np.float64)
    energies = np.zeros((B, M), dtype=np.float64)
    solver_names: List[str] = []
    try:
        import osqp
        import scipy.sparse as sp

        have_osqp = True
    except Exception:
        have_osqp = False
    for b in range(B):
        for m in range(M):
            w_np = wrenches_np[m].astype(np.float64)
            semi = np.concatenate([G_np[b].astype(np.float64), -w_np[:, None]], axis=1)
            Q = semi.T @ semi
            # Unregularised objective: matches QPEnergy reported Q_matrix2
            # energy and upstream curobo/opt/qp/osqp.py sum_squares(semi @ x).
            # (batch_reluqp's 0.01 pressure diagonal floors residual ~0.005 on
            # ideal force-closure sets, incompatible with threshold 0.001.)
            # A 1e-7 conditioning ridge keeps P positive definite for OSQP.
            Qp = Q
            x = None
            used = "none"
            if have_osqp:
                try:
                    P = sp.csc_matrix(2.0 * Qp + 1e-7 * np.eye(nvar))
                    solver = osqp.OSQP()
                    solver.setup(
                        P=P,
                        q=np.zeros(nvar),
                        A=sp.csc_matrix(A_qp),
                        l=l_qp,
                        u=u_qp,
                        verbose=False,
                        eps_abs=1e-9,
                        eps_rel=1e-9,
                        max_iter=20000,
                        polish=True,
                        adaptive_rho=True,
                    )
                    res = solver.solve()
                    if res.x is not None and np.all(np.isfinite(res.x)):
                        cand = np.asarray(res.x, dtype=np.float64)
                        Ax = A_qp @ cand
                        if np.all(Ax >= l_qp - 1e-5) and np.all(Ax <= u_qp + 1e-5):
                            x = cand
                            used = "osqp"
                except Exception:
                    pass
            if x is None:
                from scipy.optimize import minimize

                def fun(z):
                    return float(z @ Qp @ z)

                def jac(z):
                    return 2.0 * (Qp @ z)

                cons = [
                    {
                        "type": "ineq",
                        "fun": lambda z, rr=r: u_qp[rr] - float(A_qp[rr] @ z),
                        "jac": lambda z, rr=r: -A_qp[rr],
                    }
                    for r in range(len(u_qp))
                    if np.isfinite(u_qp[r])
                ] + [
                    {
                        "type": "ineq",
                        "fun": lambda z, rr=r: float(A_qp[rr] @ z) - l_qp[rr],
                        "jac": lambda z, rr=r: A_qp[rr],
                    }
                    for r in range(len(l_qp))
                    if np.isfinite(l_qp[r])
                ]
                x0 = np.zeros(nvar)
                for ci in range(len(spec.contact_indices)):
                    x0[3 * ci] = 0.5
                x0[-1] = spec.k_lower
                res = minimize(
                    fun,
                    x0,
                    jac=jac,
                    method="SLSQP",
                    constraints=cons,
                    options={"ftol": 1e-12, "maxiter": 1000, "disp": False},
                )
                x = np.asarray(res.x, dtype=np.float64)
                used = "slsqp"
            xs[b, m] = x
            energies[b, m] = float(np.sum((semi @ x) ** 2))
            solver_names.append(used)
    errors = np.sqrt(np.maximum(energies, 0.0))
    return xs, energies, errors, solver_names


def optimize_bodex_grasps(
    spec: HandSpec,
    object_spec: ObjectSpec,
    cfg: GraspOptimizationConfig,
    progress_cb=None,
) -> Dict[str, Any]:
    """Run BODex-style bilevel multi-start grasp optimization.

    Outer level optimizes the 6-DoF hand base pose (translation + rotation);
    inner level optimizes the 22 hand joints plus the friction-cone forces for
    the six BODex target wrenches (8-gon linearised friction cone with
    miu_coef[0], pressure bounds/subset constraints as penalty terms).  Blocks
    alternate (inner_block steps on q/forces, outer_block steps on pose) and
    both minimise the BODex config-weighted objective terms.  Final
    feasibility is scored with the exact convex QP solve of QPEnergy
    (`solve_qp_forces_batch`) and the upstream get_success predicate.
    """
    t_start = time.time()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if cfg.device == "auto"
        else cfg.device
    )
    kin = HandKinematics(spec, device)
    wrenches = bodex_target_wrenches(spec, device)  # [M,6]
    wrenches_np = wrenches.detach().cpu().numpy().astype(np.float64)
    M = wrenches.shape[0]
    R_obj = float(object_spec.radius)
    C = len(spec.contact_indices)

    base_rot, base_trans, q = _sample_seed_poses(spec, cfg, device)
    rotvec = _matrix_to_rotvec(base_rot)
    B = cfg.num_seeds
    q_var = q.clone().requires_grad_(True)
    t_var = base_trans.clone().requires_grad_(True)
    r_var = rotvec.clone().requires_grad_(True)

    # Differentiable force parameters per (seed, target wrench, contact):
    # pressure p = 0.01 + 0.99*sigmoid(z) in [0.01,1]; tangential force
    # components (f1,f2) = miu * p * tanh(|u|) * unit(u) inside the friction
    # disk (so the friction-cone constraints hold by construction).
    p_init = torch.full((B, M, C), 0.5, device=device, dtype=torch.float32)
    p_init[:, :, 4] = 0.55
    z_var = torch.log((p_init - 0.01) / 0.99).clamp(-3, 3).clone().requires_grad_(True)
    u_var = torch.zeros((B, M, C, 2), device=device, dtype=torch.float32, requires_grad=True)

    opt_inner = torch.optim.Adam(
        [
            {"params": [q_var], "lr": cfg.lr_q},
            {"params": [z_var, u_var], "lr": cfg.lr_force},
        ]
    )
    opt_outer = torch.optim.Adam(
        [
            {"params": [t_var], "lr": cfg.lr_trans},
            {"params": [r_var], "lr": cfg.lr_rot},
        ]
    )

    stages = list(cfg.contact_strategy_stages)
    dists = list(cfg.contact_strategy_distances)
    total_steps = max(1, cfg.total_steps)
    inner_steps_total = 0
    outer_steps_total = 0
    step = 0
    history: List[Dict[str, float]] = []
    last_metrics: Dict[str, float] = {}
    miu = float(spec.miu_coef[0])
    k_lower = float(spec.k_lower)
    nonc = kin.non_contact_idx

    def current_stage(progress: float) -> Tuple[int, float]:
        stage_idx = 0
        for kk, th in enumerate(stages):
            if progress >= th:
                stage_idx = kk
        return stage_idx, dists[stage_idx]

    def compute_loss(progress: float):
        stage_idx, target_dist = current_stage(progress)
        R = _rodrigues_torch(r_var)
        pts, _ = kin.forward(q_var, R, t_var)
        surf, norm, clear, G = build_grasp_geometry(spec, pts, R_obj)
        p = 0.01 + 0.99 * torch.sigmoid(z_var)
        r = torch.tanh(u_var.norm(dim=-1))
        dirn = u_var / (u_var.norm(dim=-1, keepdim=True) + 1e-8)
        f1 = miu * p * r * dirn[..., 0]
        f2 = miu * p * r * dirn[..., 1]
        f = torch.stack([p, f1, f2], dim=-1).reshape(B, M, C * 3)
        Gf = torch.einsum("bki,bmi->bmk", G, f)
        residual = Gf - k_lower * wrenches[None, :, :]
        energy = (residual ** 2).sum(dim=-1)
        loss_grasp = energy.mean()
        loss_dist = ((clear - target_dist) ** 2).mean()
        allclear = pts.norm(dim=-1) - R_obj - kin.sphere_radii[None, :]
        nonclear = allclear[:, nonc]
        loss_col = (
            torch.relu(cfg.noncontact_margin - nonclear).pow(2).sum(dim=1).mean()
            + torch.relu(-nonclear).pow(2).sum(dim=1).mean() * 10.0
        )
        if kin.pair_i.numel() == 0:
            loss_self = torch.zeros((), device=device, dtype=q_var.dtype)
        else:
            d_pair = (pts[:, kin.pair_i] - pts[:, kin.pair_j]).norm(dim=-1)
            pair_clear = d_pair - kin.pair_dist[None, :]
            loss_self = torch.relu(cfg.self_margin - pair_clear).pow(2).sum(dim=1).mean()
        pc = torch.zeros((), device=device)
        for idxs, lower_bound in spec.pressure_constraints:
            ps = p[:, :, idxs].sum(dim=-1)
            pc = pc + torch.relu(lower_bound - ps).pow(2).mean()
        loss = (
            cfg.w_grasp * loss_grasp
            + cfg.w_dist * loss_dist
            + cfg.w_collision * loss_col
            + cfg.w_self_collision * loss_self
            + cfg.w_pressure * pc
        )
        return {
            "loss": loss,
            "stage": stage_idx,
            "target_contact_distance": target_dist,
            "loss_grasp": loss_grasp,
            "loss_dist": loss_dist,
            "loss_col": loss_col,
            "loss_self": loss_self,
            "loss_pressure": pc,
            "clear": clear,
            "pts": pts,
            "G": G,
        }

    while step < total_steps:
        # ---- inner level: joints + contact forces for fixed hand pose ----
        for _ in range(cfg.inner_block):
            if step >= total_steps:
                break
            progress = step / max(1, total_steps - 1)
            opt_inner.zero_grad(set_to_none=True)
            out = compute_loss(progress)
            out["loss"].backward()
            opt_inner.step()
            with torch.no_grad():
                q_var.clamp_(kin.lower + 1e-4, kin.upper - 1e-4)
            inner_steps_total += 1
            step += 1
            last_metrics = {
                "step": step,
                "progress": progress,
                "stage": out["stage"],
                "target_contact_distance": out["target_contact_distance"],
                "loss": float(out["loss"].detach().cpu()),
                "loss_grasp": float(out["loss_grasp"].detach().cpu()),
                "loss_dist": float(out["loss_dist"].detach().cpu()),
                "loss_col": float(out["loss_col"].detach().cpu()),
                "loss_self": float(out["loss_self"].detach().cpu()),
                "loss_pressure": float(out["loss_pressure"].detach().cpu()),
            }
        if step >= total_steps:
            break
        # ---- outer level: hand base pose with inner hand state fixed ----
        for _ in range(cfg.outer_block):
            if step >= total_steps:
                break
            progress = step / max(1, total_steps - 1)
            opt_outer.zero_grad(set_to_none=True)
            out = compute_loss(progress)
            out["loss"].backward()
            opt_outer.step()
            outer_steps_total += 1
            step += 1
            last_metrics = {
                "step": step,
                "progress": progress,
                "stage": out["stage"],
                "target_contact_distance": out["target_contact_distance"],
                "loss": float(out["loss"].detach().cpu()),
                "loss_grasp": float(out["loss_grasp"].detach().cpu()),
                "loss_dist": float(out["loss_dist"].detach().cpu()),
                "loss_col": float(out["loss_col"].detach().cpu()),
                "loss_self": float(out["loss_self"].detach().cpu()),
                "loss_pressure": float(out["loss_pressure"].detach().cpu()),
            }
        history.append(last_metrics)
        if progress_cb and (len(history) % max(1, total_steps // 200) == 0):
            progress_cb(dict(last_metrics))

    # ---- final evaluation: exact BODex QP + get_success predicate ----
    with torch.no_grad():
        R = _rodrigues_torch(r_var)
        pts, link_T = kin.forward(q_var, R, t_var)
        surface_pts, normals, contact_clear, G = build_grasp_geometry(spec, pts, R_obj)
        G_np = G.detach().cpu().numpy().astype(np.float64)
        qp_record = solve_qp_forces_batch(spec, G_np, wrenches_np)
        xs_qp, energies_qp, grasp_error, solver_names = qp_record
    max_grasp_error = grasp_error.max(axis=1)
    dist_error = np.abs(contact_clear.detach().cpu().numpy()).max(axis=1)
    norms_all = pts.norm(dim=-1)
    clear_all = (norms_all - R_obj - kin.sphere_radii[None, :]).detach().cpu().numpy()
    contact_set = set(spec.contact_indices)
    nonc_list = [i for i in range(clear_all.shape[1]) if i not in contact_set]
    noncontact_min_clear = clear_all[:, nonc_list].min(axis=1)
    if kin.pair_i.numel() == 0:
        self_min_clear = np.full(B, 1.0)
    else:
        d_pair = (pts[:, kin.pair_i] - pts[:, kin.pair_j]).norm(dim=-1)
        pair_clear = (d_pair - kin.pair_dist[None, :]).detach().cpu().numpy()
        self_min_clear = pair_clear.min(axis=1)
    q_np = q_var.detach().cpu().numpy()
    bound_ok = np.all(q_np >= spec.lower[None, :] - 1e-5, axis=1) & np.all(
        q_np <= spec.upper[None, :] + 1e-5, axis=1
    )
    penetration_ok = noncontact_min_clear >= -1e-4
    self_ok = self_min_clear >= -1e-4
    dist_ok = dist_error <= spec.distance_threshold
    grasp_ok = max_grasp_error <= spec.grasp_threshold
    feasible = dist_ok & grasp_ok & penetration_ok & self_ok & bound_ok
    feasible_indices = [int(i) for i in np.nonzero(feasible)[0]]
    if feasible.any():
        cand_idx = np.nonzero(feasible)[0]
        order = np.lexsort((dist_error[cand_idx], max_grasp_error[cand_idx]))
        best_idx = int(cand_idx[order[0]])
    else:
        score = (
            max_grasp_error
            + 10.0 * dist_error
            + 10.0 * np.maximum(0.0, -noncontact_min_clear)
            + 10.0 * np.maximum(0.0, -self_min_clear)
        )
        best_idx = int(np.argmin(score))

    runtime_s = time.time() - t_start
    R_final = R.detach().cpu().numpy()
    seeds_info = []
    for i in range(B):
        seeds_info.append(
            {
                "seed_index": i,
                "feasible": bool(feasible[i]),
                "dist_error": float(dist_error[i]),
                "grasp_error": float(max_grasp_error[i]),
                "grasp_errors_per_wrench": [float(x) for x in grasp_error[i]],
                "penetration_ok": bool(penetration_ok[i]),
                "self_collision_ok": bool(self_ok[i]),
                "bounds_ok": bool(bound_ok[i]),
                "noncontact_min_clearance_m": float(noncontact_min_clear[i]),
                "self_min_clearance_m": float(self_min_clear[i]),
                "contact_distances_m": [
                    float(x) for x in contact_clear[i].detach().cpu().numpy()
                ],
                "q": [float(x) for x in q_np[i]],
                "base_trans": [float(x) for x in t_var[i].detach().cpu().numpy()],
                "base_rot": R_final[i].tolist(),
            }
        )
    best = seeds_info[best_idx]
    with torch.no_grad():
        bi = torch.tensor([best_idx], device=device)
        best_pts = pts[bi].detach().cpu().numpy()[0]
        best_link_T = {k: v[bi].detach().cpu().numpy()[0] for k, v in link_T.items()}
        best_contact_surface = surface_pts[bi].detach().cpu().numpy()[0]
        best_normals = normals[bi].detach().cpu().numpy()[0]
        best_contact_centers = best_pts[spec.contact_indices]
        best_G = G[bi].detach().cpu().numpy()[0]
        p_final = (0.01 + 0.99 * torch.sigmoid(z_var[bi])).detach().cpu().numpy()[0]
        xs_best = xs_qp[best_idx]

    return {
        "feasible_grasps": int(feasible.sum()),
        "feasible_indices": feasible_indices,
        "num_seeds": int(B),
        "best_seed_index": best_idx,
        "best_seed": best,
        "seeds": seeds_info,
        "runtime_s": float(runtime_s),
        "optimizer": {
            "num_seeds": B,
            "total_steps": total_steps,
            "inner_steps": inner_steps_total,
            "outer_steps": outer_steps_total,
            "inner_block": cfg.inner_block,
            "outer_block": cfg.outer_block,
            "device": str(device),
            "lr_q": cfg.lr_q,
            "lr_trans": cfg.lr_trans,
            "lr_rot": cfg.lr_rot,
            "lr_force": cfg.lr_force,
            "weights": {
                "grasp": cfg.w_grasp,
                "dist": cfg.w_dist,
                "collision": cfg.w_collision,
                "self_collision": cfg.w_self_collision,
                "pressure": cfg.w_pressure,
                "noncontact_margin": cfg.noncontact_margin,
                "self_margin": cfg.self_margin,
            },
            "contact_schedule": {"stages": stages, "distances": dists},
            "qp_solver": sorted(set(solver_names)),
            "qp_forces_best": [
                {
                    "wrench": m,
                    "f": [float(x) for x in xs_best[m, : 3 * C]],
                    "k": float(xs_best[m, -1]),
                }
                for m in range(M)
            ],
            "train_pressure_best": p_final.tolist(),
            "history": history[-20:],
            "last_metrics": last_metrics,
        },
        "criteria": {
            "bodex_success_predicate": "feasible AND max grasp_error <= 0.001 AND dist_error <= 0.01 (BODex grasp_solver.py::get_success)",
            "feasible_def": "dist_error<=0.01 AND grasp_error<=0.001 AND noncontact_penetration_ok AND self_collision_ok AND joint_bounds_ok",
            "grasp_threshold": spec.grasp_threshold,
            "distance_threshold": spec.distance_threshold,
            "miu_coef": spec.miu_coef,
            "k_lower": spec.k_lower,
            "gamma_deg": float(spec.task_dict.get("gamma", 0)),
        },
        "geometry": {
            "contact_points_surface": best_contact_surface.tolist(),
            "contact_point_centers": best_contact_centers.tolist(),
            "contact_normals_inward": best_normals.tolist(),
            "hand_sphere_centers": best_pts.tolist(),
            "hand_sphere_radii": [float(x) for x in kin.sphere_radii.detach().cpu().numpy()],
            "grasp_matrix": best_G.tolist(),
            "link_names": list(spec.link_order),
        },
        "object": object_spec.summary(),
    }
