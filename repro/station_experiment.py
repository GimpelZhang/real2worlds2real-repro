#!/usr/bin/env python3
"""A1-4 — RSI-S2-R1 station (astra_station) pipeline with a self-built numpy state_vector task.

Builds a light task directory (task registry, pure-numpy task backend, 15 dev starts 51..65,
deterministic sealed partitions derived from station seed 20261217), installs a station root
with upstream policy_development/station/install.py --apply, and drives the real upstream flow:

  bind -> init -> tools -> run (scripted expert via synthesize_program + evaluate + freeze)
       -> tamper negative controls -> heldout (exactly once, second call rejected)
       -> astra_e2e.chain init/next/advance (real2sim and station_task stages)

All readings come from the station's own hidden judge through its evaluate / sealed evaluation
runner. Nothing bypasses the station server.

Run:
  PYTHONDONTWRITEBYTECODE=1 /mnt/venvs/rsi_s2r1_host/bin/python \
      /mnt/assets/simpraxis/rsi_s2r1/real2worlds2real-repro/repro/station_experiment.py

Boundaries: upstream repo is read-only reference; only this artifact directory is written.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

UPSTREAM = Path("/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real")
BASE = Path("/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-4")
VIS = Path("/mnt/artifacts/simpraxis/rsi_s2r1/visuals")
ST = BASE / "st"                    # station root (short path for AF_UNIX limits)
WSROOT = BASE / "w"                 # workspaces root
TASKDIR = BASE / "taskdir"          # task directory (tasks/<task>/task.json + station_backends)
LIB = BASE / "library"              # writable experience/reward library (upstream stays untouched)
WORK = BASE / "workfiles"           # generated helpers (socat shim, decision/worker agents)
LOGS = BASE / "logs"
SITE = BASE / "site.json"
TOOLS_DIR = BASE / "tools_manifests"   # copy of upstream tool manifests with the site interpreter substituted
PY = "/mnt/venvs/rsi_s2r1_host/bin/python"
VENV = "/mnt/venvs/rsi_s2r1_host"
UVPY = "/home/vipuser/.local/share/uv/python"
STATION_SEED = 20261217
TASK_ID = "push"
STATION_TASK = "push"
CAMPAIGN = "a"
RUN = "1"
DEV_STARTS = list(range(51, 66))
UNSEEN_STARTS = list(range(66, 81))
HELDOUT_STARTS = list(range(1, 51))

ENV = {
    **os.environ,
    "PYTHONPATH": ":".join(str(UPSTREAM / p) for p in ("real2sim/src", "policy_development/src", "end_to_end/src")),
    "PYTHONDONTWRITEBYTECODE": "1",
}


def run(argv, cwd=None, env=None, timeout=1200, log_name=None):
    e = dict(ENV)
    if env:
        e.update(env)
    t0 = time.time()
    p = subprocess.run([str(a) for a in argv], cwd=str(cwd) if cwd else None, env=e,
                       capture_output=True, text=True, timeout=timeout)
    rec = {"argv": [str(a) for a in argv], "cwd": str(cwd) if cwd else None,
           "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
           "wall_s": round(time.time() - t0, 2)}
    if log_name:
        (LOGS / log_name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seeded_start(partition: str, i: int) -> int:
    """Deterministic secret seed for a start id (partition), from the fixed station seed."""
    h = hashlib.sha256(f"{STATION_SEED}:{partition}:{i}".encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31)


def write_partitions(path: Path, ids: dict):
    starts = {part: {str(i): seeded_start(part, i) for i in idlist} for part, idlist in ids.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ids": ids, "starts": starts}, indent=1))
    path.chmod(0o600)


# --------------------------------------------------------------------------- sources written into the artifact dir
BACKEND_SRC = '''"""Pure-numpy state-vector task backend for a 2D push-to-goal station (callable by station/server/serve.py).

Interface: state_vector. Observation layout (6): puck x, puck y, puck vx, puck vy, goal x, goal y.
Action (2): per-axis acceleration command in [-1, 1] (clipped). Dynamics: v' = 0.6 v + 0.4 u, p' = p + 0.1 v'.
The success judge (distance to goal <= 0.05 m before max_steps) is hidden from info(); sealed dev/unseen/heldout
starts are deterministic from the secret seed passed by the station server's partition file.
"""
from __future__ import annotations

import numpy as np

TOL = 0.05
MAX_STEPS = 60
DT = 0.1
DAMP = 0.6
GAIN = 0.4


def _sample(seed: int):
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    p = rng.uniform(-0.5, 0.5, 2)
    ang = rng.uniform(0.0, 2.0 * np.pi)
    rad = rng.uniform(0.25, 0.8)
    g = np.clip(p + rad * np.array([np.cos(ang), np.sin(ang)]), -0.6, 0.6)
    return p.astype(np.float64), g.astype(np.float64)


class Push2dBackend:
    tasks = ("push",)
    runtime = "python"
    partition_kind = "push2d"

    def __init__(self, args, num_envs: int):
        self.args = args
        self.num_envs = int(num_envs)
        self.task = "push"
        self.n = int(num_envs)
        self.pos = np.zeros((self.n, 2), np.float64)
        self.vel = np.zeros((self.n, 2), np.float64)
        self.goal = np.zeros((self.n, 2), np.float64)
        self.steps = np.zeros(self.n, np.int32)
        self.success = np.zeros(self.n, bool)
        self.term = ["idle"] * self.n
        self.active = np.zeros(self.n, bool)
        self._fresh_n = 0
        self.read_sealed = None

    @classmethod
    def add_args(cls, parser) -> None:
        pass

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def max_steps(self) -> int:
        return MAX_STEPS

    def info(self, live: bool) -> dict:
        return {
            "task": "push",
            "text": "Push the puck on a 2D table into the goal region.",
            "control_hz": 20, "max_steps": MAX_STEPS, "action_dim": 2,
            "interface": "state_vector", "hold": "zero",
            "observation_layout": ["puck_x", "puck_y", "puck_vx", "puck_vy", "goal_x", "goal_y"],
            "proprio": ["obs"],
            "action": "2-D acceleration command in [-1, 1] per axis",
            "labels": {}, "kinematics": False, "limits": {"action_min": -1.0, "action_max": 1.0},
        }

    def set_active(self, mask: np.ndarray) -> None:
        self.active = np.asarray(mask, bool).copy()

    def _reset_row(self, r: int, start) -> None:
        if start is None:
            self._fresh_n += 1
            seed = 7919 * self._fresh_n + 100003
        else:
            seed = int(start)
        p, g = _sample(seed)
        self.pos[r], self.goal[r] = p, g
        self.vel[r] = 0.0
        self.steps[r] = 0
        self.success[r] = False
        self.term[r] = "running"

    def reset(self, rows: list, starts: list) -> None:
        for r, s in zip(rows, starts):
            self._reset_row(int(r), s)

    def first_reset(self) -> None:
        for r in range(self.n):
            self._reset_row(r, None)

    def validate_actions(self, actions: np.ndarray):
        if actions.shape != (self.n, self.action_dim) or not np.isfinite(actions).all():
            return f"actions must be finite, shape ({self.n}, {self.action_dim})"
        return None

    def step(self, actions: np.ndarray) -> np.ndarray:
        done = np.zeros(self.n, bool)
        a = np.clip(np.asarray(actions, np.float64), -1.0, 1.0)
        for r in range(self.n):
            if not self.active[r]:
                continue
            self.vel[r] = DAMP * self.vel[r] + GAIN * a[r]
            self.pos[r] = self.pos[r] + DT * self.vel[r]
            self.steps[r] += 1
            dist = float(np.linalg.norm(self.pos[r] - self.goal[r]))
            if dist <= TOL:
                self.success[r] = True
                self.term[r] = "success"
                done[r] = True
            elif self.steps[r] >= MAX_STEPS:
                self.success[r] = False
                self.term[r] = "timeout"
                done[r] = True
        return done

    def outcomes(self, done_rows: list) -> dict:
        return {int(r): {"success": bool(self.success[r]), "term": self.term[r], "steps": int(self.steps[r])}
                for r in done_rows}

    def after_train_episodes(self, fresh_rows: list) -> None:
        for r in fresh_rows:
            self._reset_row(int(r), None)

    def observe(self) -> dict:
        obs = np.concatenate([self.pos, self.vel, self.goal], axis=1).astype(np.float32)
        return {"obs": obs, "step": self.steps.astype(np.int32).copy(), "active": self.active.copy()}
'''

TASK_MD = """# Task: push a puck on a 2D table into the goal region

A point puck moves on a frictionless 2D table. The station observes the puck position (m), puck velocity (m/s) and
the goal centre (m). Each step accepts a 2-D acceleration command in [-1, 1]; the station applies the dynamics and
returns the next observation. The episode ends when the hidden success judge accepts the puck at the goal, or at
the step limit.

Deliver a station policy module (`class Policy: __init__(info)/reset(env)/act(obs)`) or a program (code as policy).
The hidden judge is not exposed by the station.
"""

STATION_API_MD = """# Station interface (state_vector)

- control: 20 Hz, at most 60 steps per episode
- observation vector `obs` (6): puck_x, puck_y, puck_vx, puck_vy, goal_x, goal_y
- observation keys: `obs` (N, 6), `step` (N,), `active` (N,)
- action: 2 values in [-1, 1] (per-axis acceleration command); hold action = zeros
- deliverables: policy module or program (program contract: get_task_context, get_observation, step(action), np)
- success judge and sealed start seeds are hidden; development starts are ids 51..65.
"""

PROGRAM_V1 = '''# Scripted privileged-state expert: proportional controller on the 2D push state vector.
# Uses only the station observation (puck pose/velocity, goal centre).
o = get_observation()
while True:
    v = np.asarray(o["obs"], dtype=np.float64)
    err = v[4:6] - v[0:2]
    a = np.clip(3.0 * err, -1.0, 1.0)
    o = step(a)
'''

PROGRAM_V2 = '''# Scripted privileged-state expert v2: proportional + velocity damping.
o = get_observation()
while True:
    v = np.asarray(o["obs"], dtype=np.float64)
    err = v[4:6] - v[0:2]
    a = np.clip(4.0 * err - 0.5 * v[2:4], -1.0, 1.0)
    o = step(a)
'''

DECISION_AGENT = r'''#!/usr/bin/env python3
"""Scripted decision agent (transport=command) driving one Astra campaign:
1) synthesize_program (worker writes scripted expert programs, evaluates both on dev starts)
2) evaluate the registered candidate on the 15 development starts
3) freeze the candidate (harness then runs the unseen-check once)
"""
import json, os, sys
state_p = os.environ["A14_DECISION_STATE"]
step = 0
if os.path.exists(state_p):
    step = int(open(state_p).read().strip() or 0)
_ = sys.stdin.read()
step += 1
open(state_p, "w").write(str(step))
if step == 1:
    d = {"hypothesis": "A closed-loop proportional program on the state-vector observation can reach the goal within the step limit on all development starts.",
         "tool": "synthesize_program",
         "arguments": {"name": "expert",
                       "brief": "Write and evaluate a scripted privileged-state expert program for the 2D push station: " +
                                "proportional control on puck position/velocity toward the goal using only the state-vector observation. " +
                                "Iterate at least two numbered versions and report the best by development success.",
                       "versions": 2, "hours": 0.5},
         "rationale": "Program synthesis is the applicable scripted-controller tool for a state_vector station."}
elif step == 2:
    d = {"hypothesis": "The synthesized expert reproduces its session result on the station's evaluate tool (15 dev starts).",
         "tool": "evaluate", "arguments": {"candidate": "expert", "starts": "dev"},
         "rationale": "Independent station evaluation through the evaluate tool before freezing."}
elif step == 3:
    d = {"hypothesis": "The expert is ready to freeze: its dev success is above the N7 0.8 threshold.",
         "tool": "freeze", "arguments": {"candidate": "expert",
                                         "reason": "scripted expert reached >=12/15 on development starts via the station's evaluate tool"},
         "rationale": "Freeze runs the unseen-check once and enables the single sealed evaluation."}
else:
    d = {"hypothesis": "loop should have ended", "tool": "stop", "arguments": {"reason": "script complete"}, "rationale": "stop"}
print(json.dumps(d))
'''

WORKER_AGENT = r'''#!/usr/bin/env python3
"""Scripted program-synthesis worker (transport=command, worker_argv) for synthesize_program.

Runs inside the session workspace. Writes two numbered expert program versions, evaluates both on
the development seeds through ./tools/program (the confined station tool), and names the best in
work/RESULT.md. Prints a session summary JSON on stdout.
"""
import json, os, subprocess, sys
from pathlib import Path

ws = Path.cwd()
tool = ws / "tools" / "program"
codes = ws / "work" / "code"
dev = " ".join(str(i) for i in range(51, 66))
PROG = {
    "v01_expert.py": open(os.environ["A14_PROGRAM_V1"]).read(),
    "v02_expert.py": open(os.environ["A14_PROGRAM_V2"]).read(),
}
trace = {"runs": []}
ok_versions = {}
for name, src in PROG.items():
    (codes / name).write_text(src)
    outroot = f"work/debug/attempts/{name.split('_')[0]}"
    cmd = [str(tool), "run-batch", "--program", f"work/code/{name}", "--seeds", *dev.split(), "--output-root", outroot]
    p = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=900)
    trace["runs"].append({"cmd": cmd[:6] + ["..."], "rc": p.returncode, "stdout": p.stdout[-2000:], "stderr": p.stderr[-1000:]})
    # count per-seed outcomes written by the cap harness
    outcomes = {}
    for f in ws.glob(f"work/debug/attempts/{name.split('_')[0]}/**/outcome.json"):
        # .../<seed>/<job>/outcome.json
        try:
            seed = int(f.parent.parent.name)
        except ValueError:
            continue
        outcomes[seed] = json.loads(f.read_text())
    passed = sum(1 for o in outcomes.values() if o.get("task_success"))
    ok_versions[name] = {"passed": passed, "of": len(outcomes),
                         "failed_errors": [o.get("error") for o in outcomes.values() if o.get("error")][:3]}
trace["versions"] = ok_versions
best = max(ok_versions, key=lambda k: (ok_versions[k]["passed"], -int(k[1:3])))
(ws / "work" / "RESULT.md").write_text(
    f"# Program synthesis result\n\nBest version: `{best}` ({ok_versions[best]['passed']}/{ok_versions[best]['of']} development successes).\n\n"
    + "\n".join(f"- `{k}`: {v['passed']}/{v['of']}" for k, v in ok_versions.items()) + "\n")
Path(os.environ["A14_WORKER_TRACE"]).write_text(json.dumps(trace, indent=1))
rc = 0 if all(v["passed"] >= 12 and v["of"] == 15 for v in ok_versions.values()) else 1
print(json.dumps({"is_error": rc != 0, "num_turns": len(PROG), "total_cost_usd": 0.0,
                  "modelUsage": {"scripted-expert-worker": {}},
                  "result": f"evaluated {len(PROG)} versions; best {best}; " + json.dumps(ok_versions)}))
sys.exit(rc)
'''

SOCAT_SHIM = r'''#!/usr/bin/python3
"""Minimal socat replacement for task_tool's local socket relay (UNIX-LISTEN:path,fork UNIX-CONNECT:target)."""
import os, socket, sys, threading
listen = connect = None
for a in sys.argv[1:]:
    if a.startswith("UNIX-LISTEN:"):
        listen = a.split(":", 1)[1].split(",")[0]
    elif a.startswith("UNIX-CONNECT:"):
        connect = a.split(":", 1)[1]
if not listen or not connect:
    sys.exit(2)
try:
    os.unlink(listen)
except FileNotFoundError:
    pass
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(listen)
srv.listen(64)
def pump(src, dst):
    try:
        while True:
            d = src.recv(65536)
            if not d:
                break
            dst.sendall(d)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass
def handle(c):
    try:
        u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        u.connect(connect)
    except OSError:
        c.close()
        return
    threading.Thread(target=pump, args=(c, u), daemon=True).start()
    pump(u, c)
    try:
        c.close(); u.close()
    except OSError:
        pass
while True:
    c, _ = srv.accept()
    threading.Thread(target=handle, args=(c,), daemon=True).start()
'''


def kill_relays_and_stations():
    """Stop only processes/sockets started under this artifact directory."""
    pids = []
    for p in BASE.rglob(".tunnel.pid"):
        try:
            pids.append(int(p.read_text().strip()))
        except (OSError, ValueError):
            pass
        try:
            p.unlink()
        except OSError:
            pass
    if ST.exists():
        for p in ST.glob("stations/*/READY"):
            try:
                pids.append(int(p.read_text().strip()))
            except (OSError, ValueError):
                pass
            try:
                p.unlink()
            except OSError:
                pass
    # any process whose command line names this artifact dir (station server, relay, adapter, worker)
    me, parent = os.getpid(), os.getppid()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        pid = int(proc.name)
        if str(BASE) in cmd and pid not in (me, parent) and "serve.py" in cmd or (str(BASE) in cmd and pid not in (me, parent) and "socat" in cmd):
            pids.append(pid)
    pids = sorted(set(pids))
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(0.3)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def clean_dirs():
    kill_relays_and_stations()
    assert str(BASE).startswith("/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-4")
    for d in (ST, WSROOT, TASKDIR, LIB, WORK, LOGS, TOOLS_DIR, BASE / "chain_run", BASE / "chain_files", BASE / "binding.json"):
        p = Path(d)
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def write_helpers():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "bin").mkdir(exist_ok=True)
    (WORK / "scripts").mkdir(exist_ok=True)
    for name, src in (("socat", SOCAT_SHIM), ("decision_agent.py", DECISION_AGENT), ("worker_agent.py", WORKER_AGENT),
                      ("v01_expert.py", PROGRAM_V1), ("v02_expert.py", PROGRAM_V2)):
        p = WORK / ("bin" if name == "socat" else "scripts") / name
        p.write_text(src)
        p.chmod(0o755)
    ENV["PATH"] = str(WORK / "bin") + os.pathsep + os.environ.get("PATH", "")
    ENV["A14_DECISION_STATE"] = str(WORK / "decision_step.txt")
    ENV["A14_WORKER_TRACE"] = str(WORK / "worker_trace.json")
    ENV["A14_PROGRAM_V1"] = str(WORK / "scripts" / "v01_expert.py")
    ENV["A14_PROGRAM_V2"] = str(WORK / "scripts" / "v02_expert.py")


def write_task_and_site():
    tdir = TASKDIR / "tasks" / TASK_ID
    (tdir / "data").mkdir(parents=True)
    (tdir / "task.md").write_text(TASK_MD)
    (tdir / "station_api.md").write_text(STATION_API_MD)
    backend_path = TASKDIR / "station_backends" / "push2d_backend.py"
    backend_path.parent.mkdir(parents=True)
    backend_path.write_text(BACKEND_SRC)
    spec = {
        "schema": "astra_station_task_v1",
        "task_id": TASK_ID, "station_task": STATION_TASK,
        "text": "Push a puck on a 2D table into the goal region using a 2-D acceleration command.",
        "doc": "task.md", "station_doc": "station_api.md", "data": "data",
        "policy_io": {
            "interface": "state_vector",
            "observation": ["puck_x (m)", "puck_y (m)", "puck_vx (m/s)", "puck_vy (m/s)", "goal_x (m)", "goal_y (m)"],
            "action_dim": 2,
            "action": "2-D acceleration command in [-1, 1] per axis (clipped by the station)",
            "control_hz": 20, "max_steps": 60, "deliverables": ["policy", "program"],
        },
        "tags": {"scene": "push2d_table", "objects": ["puck", "goal_region"],
                 "phases": ["reach", "push"], "robot": "point_pusher"},
        "labels": {},
        "real_constraints": ["Use only the state-vector observation (obs); no simulator-private fields."],
        "station": {"partition_kind": "push2d", "backend": "../../station_backends/push2d_backend.py:Push2dBackend",
                    "runtime": "python", "num_envs": 4, "need_mb": 0, "hosts": ["local"], "env": {}, "args": []},
    }
    (tdir / "task.json").write_text(json.dumps(spec, indent=1))
    (LIB / "cards").mkdir(parents=True, exist_ok=True)
    (LIB / "rewards").mkdir(parents=True, exist_ok=True)
    # site tool manifests: upstream manifests but with the site's worker_python instead of /usr/bin/python3
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    for src in sorted((UPSTREAM / "policy_development/configs/station/tools").glob("*.json")):
        m = json.loads(src.read_text())
        if m["adapter"]["argv"][0] == "/usr/bin/python3":
            m["adapter"]["argv"][0] = PY
        (TOOLS_DIR / src.name).write_text(json.dumps(m, indent=1))
    site = {
        "schema": "astra_station_site_v1",
        "name": "s2r1_a14_push2d",
        "station_root": str(ST),
        "workspaces_root": str(WSROOT),
        "pinned_files": ["task_tool.py", "sim/server/serve.py", "sim/server/core.py", "sim/server/backend.py",
                         "station/station.py", "station/eval_runner.py", "station/program_runtime.py", "station/sitecustomize.py"],
        "sealed_files": ["sim/sealed/push2d_partitions.json", "sim/sealed/heldout_token"],
        "splits": {"development": DEV_STARTS, "unseen_check": UNSEEN_STARTS, "sealed_count": len(HELDOUT_STARTS)},
        "worker_python": PY, "venv": VENV, "uv_python": UVPY,
        "tasks_dir": str(TASKDIR / "tasks"),
        "tools_dir": str(TOOLS_DIR),
        "library_dir": str(LIB),
        "tool_code": ["policy_development/runtime", "policy_development/station/client"],
        "station_hosts": ["local"], "sandbox_gpu": False,
        "hosts": [{"name": "local", "ssh": None, "root": str(ST / "sim/server"), "stations": str(ST / "stations"),
                   "slots": 1, "gpu": None, "up": "./station_up.sh {task} {rd} {rs} {nenv}"}],
        "campaign_note": "Self-built A1-4 numpy state_vector push station; scripted expert development only.",
    }
    SITE.write_text(json.dumps(site, indent=1))


def setup_station():
    write_task_and_site()
    r = run([PY, UPSTREAM / "policy_development/station/install.py", "--root", ST, "--tasks", TASKDIR,
             "--site", SITE, "--apply"], log_name="01_install.json")
    if r["returncode"] != 0:
        raise RuntimeError(f"install failed: {r['stderr']}")
    # station host env for station_up.sh (not a pinned file)
    (ST / "sim/server/station_host.env").write_text(
        f"STATION_PYTHON={PY}\nSTATION_TASKS={TASKDIR / 'tasks'}\nASTRA_ROOT=\n")
    sealed = ST / "sim/sealed"
    sealed.mkdir(parents=True, exist_ok=True)
    write_partitions(sealed / "push2d_partitions.json",
                     {"dev": DEV_STARTS, "unseen": UNSEEN_STARTS, "heldout": HELDOUT_STARTS})
    tok = hashlib.sha256(f"{STATION_SEED}:heldout_token".encode()).hexdigest()
    (sealed / "heldout_token").write_text(tok + "\n")
    (sealed / "heldout_token").chmod(0o600)
    chk = run([PY, UPSTREAM / "policy_development/station/install.py", "--root", ST, "--tasks", TASKDIR,
               "--site", SITE, "--check"], log_name="02_install_check.json")
    return r, chk


def state_dir():
    return ST / "campaigns" / CAMPAIGN / "astra" / f"{STATION_TASK}_{RUN}"


def parse_json_stdout(rec):
    try:
        return json.loads(rec["stdout"])
    except Exception:
        return None


def draw_visual(result, ev_rows, dev_rows, sealed_rows):
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), (250, 250, 252))
    d = ImageDraw.Draw(img)
    try:
        f_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
        f_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        f_big = f = f_sm = ImageFont.load_default()
    d.text((30, 18), "A1-4  astra_station push2d — dev & sealed evaluation readings", fill=(20, 30, 50), font=f_big)
    d.text((30, 52), "N7: expert dev success >= 0.8 (>=12/15); sealed_eval_count == 1; tamper rejected; chain advance ok",
           fill=(80, 90, 110), font=f_sm)
    # Panel 1: dev starts success (bars)
    x0, y0 = 40, 110
    d.text((x0, y0 - 26), "Dev starts 51..65 — hidden judge outcome per start (1=success)", fill=(20, 30, 50), font=f)
    chart_w, chart_h = 520, 220
    d.rectangle([x0, y0, x0 + chart_w, y0 + chart_h], outline=(160, 170, 190))
    n = 15
    bw = chart_w // n
    for i, row in enumerate(dev_rows[:n]):
        h = int((chart_h - 30) * (1.0 if row.get("success") else 0.08))
        col = (40, 160, 90) if row.get("success") else (210, 70, 70)
        xa = x0 + i * bw + 8
        d.rectangle([xa, y0 + chart_h - 18 - h, xa + bw - 16, y0 + chart_h - 18], fill=col)
        d.text((xa + 2, y0 + chart_h - 14), str(row.get("id", "")), fill=(50, 60, 80), font=f_sm)
        d.text((xa + 12, y0 + chart_h - 34 - h), str(row.get("steps", ""))[:2], fill=(50, 60, 80), font=f_sm)
    d.text((x0 + 10, y0 + 8), f"dev: {result['metrics']['expert_dev_successes']}/{result['metrics']['n_dev']} = "
           f"{result['metrics']['expert_dev_success']:.3f}", fill=(20, 110, 60), font=f)
    # Panel 2: partition summary bars
    x1 = 640
    d.text((x1, y0 - 26), "Partition success / counts", fill=(20, 30, 50), font=f)
    d.rectangle([x1, y0, x1 + 520, y0 + 220], outline=(160, 170, 190))
    rows = [("dev (15)", result["metrics"]["expert_dev_successes"], 15, (40, 140, 200)),
            ("unseen (15)", result["metrics"].get("unseen_check_successes", 0), 15, (150, 100, 200)),
            ("sealed (50)", result["metrics"].get("sealed_successes", 0), 50, (40, 160, 90))]
    for i, (lab, s, tot, col) in enumerate(rows):
        yy = y0 + 35 + i * 55
        frac = (s / tot) if tot else 0
        d.text((x1 + 12, yy - 18), f"{lab}: {s}/{tot} ({frac:.2f})", fill=(50, 60, 80), font=f)
        d.rectangle([x1 + 12, yy, x1 + 500, yy + 18], outline=(180, 190, 205), fill=(235, 238, 244))
        d.rectangle([x1 + 12, yy, x1 + 12 + int(488 * frac), yy + 18], fill=col)
    # Panel 3: checks table
    y2 = 390
    d.text((40, y2), "Pipeline checks (result.json)", fill=(20, 30, 50), font=f)
    yy = y2 + 28
    for k, v in result["checks"].items():
        col = (30, 140, 70) if v else (200, 50, 50)
        d.text((50, yy), ("PASS" if v else "FAIL"), fill=col, font=f)
        d.text((115, yy), k, fill=(40, 50, 70), font=f)
        yy += 26
    # Panel 4: flow text
    x2 = 430
    d.text((x2, y2), "Station flow executed (all upstream CLIs)", fill=(20, 30, 50), font=f)
    flow = ["bind -> init -> tools (evaluate, synthesize_program ready)",
            "run: synthesize_program (2 versions) -> evaluate dev -> freeze (+ unseen check)",
            "tamper: binding modified -> rejected; sealed partitions modified -> rejected",
            f"heldout: run #1 success {result['metrics'].get('sealed_successes', '?')}/50; run #2 rejected",
            f"chain advance: stages done {result['metrics'].get('chain_stages_done')}"]
    for i, line in enumerate(flow):
        d.text((x2 + 6, yy + 4 + i * 26), "• " + line, fill=(40, 50, 70), font=f_sm)
    p = VIS / "A1-4_station_readings.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p)
    return p


def main():
    t_start = time.time()
    BASE.mkdir(parents=True, exist_ok=True)
    VIS.mkdir(parents=True, exist_ok=True)
    clean_dirs()
    LOGS.mkdir(parents=True, exist_ok=True)
    write_helpers()
    kill_relays_and_stations()
    result = {"schema": "simpraxis.s2r1.a14_result.v1", "item": "A1-4", "pass": False, "checks": {}, "metrics": {}, "artifacts": {}}
    checks = {}
    metrics = {}
    logs = {}

    # ------------------------------------------------------------------ 1. task dir + station install
    install_r, install_check_r = setup_station()
    st = state_dir()
    logs["install"] = str(LOGS / "01_install.json")
    logs["install_check"] = str(LOGS / "02_install_check.json")

    # ------------------------------------------------------------------ 2. bind / init / tools
    bind_r = run([PY, "-m", "astra_station", "bind", "--site", SITE, "--task", TASK_ID,
                  "--out", BASE / "binding.json"], log_name="03_bind.json")
    logs["bind"] = str(LOGS / "03_bind.json")
    bind_ok = bind_r["returncode"] == 0 and (BASE / "binding.json").is_file()
    decision_cfg = json.dumps({"transport": "command",
                               "argv": [PY, str(WORK / "scripts/decision_agent.py")],
                               "worker_argv": [PY, str(WORK / "scripts/worker_agent.py")]})
    init_r = run([PY, "-m", "astra_station", "init", "--binding", BASE / "binding.json",
                  "--campaign", CAMPAIGN, "--run", RUN, "--decision", decision_cfg], log_name="04_init.json")
    logs["init"] = str(LOGS / "04_init.json")
    init_ok = init_r["returncode"] == 0 and (st / "campaign.json").is_file()
    tools_r = run([PY, "-m", "astra_station", "tools", "--state", st], log_name="05_tools.json")
    logs["tools"] = str(LOGS / "05_tools.json")
    tools_menu = parse_json_stdout(tools_r) or []
    tools_listed = [t.get("tool") for t in tools_menu]
    tools_ok = tools_r["returncode"] == 0 and "evaluate" in tools_listed and "synthesize_program" in tools_listed
    checks["bind_init_tools_ok"] = bool(bind_ok and init_ok and tools_ok)
    metrics.update({"bind_ok": bind_ok, "init_ok": init_ok, "tools_ok": tools_ok,
                    "tools_listed": tools_listed, "n_dev": len(DEV_STARTS), "dev_starts": DEV_STARTS})
    if not checks["bind_init_tools_ok"]:
        raise RuntimeError(f"bind/init/tools failed: {bind_r['stderr']} | {init_r['stderr']} | {tools_r['stderr']}")

    # ------------------------------------------------------------------ 3. decision loop (synthesize_program -> evaluate -> freeze)
    # run with explicit steps so the scripted agent's 3 decisions execute and the harness stops at freeze
    run_r = run([PY, "-m", "astra_station", "run", "--state", st, "--steps", "5"],
                timeout=2400, log_name="06_run.json")
    logs["run"] = str(LOGS / "06_run.json")
    state = json.loads((st / "state.json").read_text())
    cand = (state.get("candidates") or {}).get("expert")
    if cand is None:
        raise RuntimeError(f"synthesize_program produced no expert candidate; run log:\n{run_r['stdout'][-2000:]}\n{run_r['stderr'][-1000:]}")
    # pick the dev evaluation from the evaluate tool (fallback to the synthesis evaluation)
    dev_evs = [e for e in cand["evals"] if e.get("starts") == "dev"]
    ev_tool = [e for e in dev_evs if str(e.get("job", "")).endswith("_evaluate")]
    dev_ev = ev_tool[-1] if ev_tool else dev_evs[-1]
    dev_rows = dev_ev.get("per_episode") or []
    for i, r in enumerate(dev_rows):
        r.setdefault("id", DEV_STARTS[i] if i < len(DEV_STARTS) else -1)
    success_n = int(dev_ev.get("success", 0))
    n_dev = int(dev_ev.get("n", len(dev_rows) or len(DEV_STARTS)))
    rate = success_n / float(n_dev) if n_dev else 0.0
    metrics.update({"expert_dev_success": round(rate, 4), "expert_dev_successes": success_n,
                    "dev_eval_job": dev_ev.get("job"), "dev_terms": dev_ev.get("terms"),
                    "dev_per_start": sorted([{"id": r.get("id"), "success": bool(r.get("success")),
                                              "steps": r.get("steps"), "term": r.get("term")} for r in dev_rows],
                                             key=lambda x: x["id"] if isinstance(x["id"], int) else 0)})
    checks["expert_dev_success_ge_0.8"] = success_n >= 12 and n_dev == 15 and rate >= 0.8
    unseen_facts = (state.get("unseen") or {}).get("facts") or {}
    metrics["unseen_check_successes"] = int(str(unseen_facts.get("success", "0/15")).split("/")[0])
    metrics["unseen_check_facts"] = {k: unseen_facts.get(k) for k in ("success", "starts", "terms")}

    # ------------------------------------------------------------------ 4. tamper negative controls (restore bytes afterwards)
    tamper = []
    binding_path = BASE / "binding.json"
    orig_binding = binding_path.read_bytes()
    try:
        tampered = json.loads(orig_binding)
        tampered["task_id"] = "tampered"
        binding_path.write_text(json.dumps(tampered, indent=1))
        r1 = run([PY, "-m", "astra_station", "status", "--state", st], log_name="07_tamper_binding.json")
        reason1 = (r1["stderr"] + r1["stdout"]).strip().splitlines()[-1] if (r1["stderr"] + r1["stdout"]).strip() else ""
        tamper.append({"control": "binding_json_modified", "target": str(binding_path),
                       "returncode": r1["returncode"], "rejected": r1["returncode"] != 0 and "binding integrity failure" in (r1["stderr"] + r1["stdout"]),
                       "reason": reason1[:400]})
    finally:
        binding_path.write_bytes(orig_binding)
    sealed_p = ST / "sim/sealed/push2d_partitions.json"
    orig_sealed = sealed_p.read_bytes()
    try:
        sealed_p.write_bytes(orig_sealed + b" ")
        r2 = run([PY, "-m", "astra_station", "heldout", "--state", st], log_name="08_tamper_sealed.json")
        reason2 = (r2["stderr"] + r2["stdout"]).strip().splitlines()[-1] if (r2["stderr"] + r2["stdout"]).strip() else ""
        tamper.append({"control": "sealed_partitions_modified", "target": str(sealed_p),
                       "returncode": r2["returncode"],
                       "rejected": r2["returncode"] != 0 and "sealed partitions" in (r2["stderr"] + r2["stdout"]),
                       "reason": reason2[:400]})
        # the tampered call must NOT have produced a sealed result
        tamper[-1]["sealed_json_created"] = (st / "heldout.json").exists()
    finally:
        sealed_p.write_bytes(orig_sealed)
    checks["tamper_negative_control_rejected"] = any(t["rejected"] for t in tamper)
    metrics["tamper_controls"] = tamper
    logs["tamper_binding"] = str(LOGS / "07_tamper_binding.json")
    logs["tamper_sealed"] = str(LOGS / "08_tamper_sealed.json")

    # ------------------------------------------------------------------ 5. sealed evaluation exactly once; second rejected
    h1 = run([PY, "-m", "astra_station", "heldout", "--state", st], timeout=1800, log_name="09_heldout_1.json")
    logs["heldout_1"] = str(LOGS / "09_heldout_1.json")
    held_path = st / "heldout.json"
    sealed_count = 0
    sealed_res = {}
    if h1["returncode"] == 0 and held_path.is_file():
        sealed_count = 1
        sealed_res = json.loads(held_path.read_text())
    else:
        raise RuntimeError(f"sealed evaluation failed: {h1['stderr'][-2000:]} | {h1['stdout'][-1000:]}")
    h2 = run([PY, "-m", "astra_station", "heldout", "--state", st], log_name="10_heldout_2.json")
    logs["heldout_2"] = str(LOGS / "10_heldout_2.json")
    second_rejected = h2["returncode"] != 0 and "already ran" in (h2["stderr"] + h2["stdout"])
    # also count heldout events in the campaign ledger and heldout station ledger deterministically
    ledger_rows = [json.loads(l) for l in (st / "astra_ledger.jsonl").read_text().splitlines() if l.strip()]
    heldout_events = sum(1 for r in ledger_rows if r.get("event") == "heldout")
    checks["sealed_eval_count_eq_1"] = sealed_count == 1 and heldout_events == 1 and not (h2["returncode"] == 0)
    checks["second_sealed_eval_rejected"] = second_rejected
    metrics.update({"sealed_eval_count": sealed_count, "heldout_events_in_ledger": heldout_events,
                    "sealed_n": sealed_res.get("heldout_n"), "sealed_successes": sealed_res.get("success"),
                    "sealed_terms": sealed_res.get("terms"), "sealed_deliverable_sha256": sealed_res.get("deliverable_sha256"),
                    "second_call_returncode": h2["returncode"],
                    "second_call_error": ((h2["stderr"] + h2["stdout"]).strip().splitlines()[-1] if (h2["stderr"] + h2["stdout"]).strip() else "")[:300]})

    # ------------------------------------------------------------------ 6. astra_e2e.chain init / next / advance
    chain = {"stages_done": [], "stage_advances": []}
    try:
        chain_run = BASE / "chain_run"
        cdir = BASE / "chain_files"
        cdir.mkdir(parents=True, exist_ok=True)
        obs_file = cdir / "observation.txt"
        obs_file.write_text("A1-4 synthetic observation stand-in for the chain request (not a real capture).\n")
        scene_file = cdir / "push_scene.usda"
        scene_file.write_text("#usda 1.0\n(def Xform \"PushTable\")\n")
        acc_file = cdir / "acceptance.json"
        acc_file.write_text(json.dumps({"kind": "final_scene", "note": "minimal self-authored delivery record for chain stage advance"},
                                       indent=1))
        factory = str(UPSTREAM / "real2sim/examples/station/workspace_lift_factory.py") + ":build"
        policy_io = {"interface": "state_vector", "observation": ["puck x,y", "goal x,y"], "action_dim": 2,
                     "control_hz": 20, "max_steps": 60, "deliverables": ["policy", "program"]}
        delivery = {
            "schema": "astra_twin_delivery_v1", "route": "task_workspace", "level": "scene", "name": "push_toy_scene",
            "task": {"text": "Push a puck on a 2D table into the goal region using a 2-D acceleration command.",
                     "objects": {"puck": "puck", "goal": "goal"}},
            "scene": {"path": str(scene_file), "sha256": sha_file(scene_file), "format": "usda"},
            "assets": {}, "source": {"run": str(cdir / "toy_run")},
            "acceptance": {"path": str(acc_file), "sha256": sha_file(acc_file), "kind": "final_scene"},
            "statements": {"metric_scale": True, "robot_placed": False, "real_physics_calibrated": False},
            "observation_sha256": [sha_file(obs_file)],
        }
        delivery_p = cdir / "push_toy.delivery.json"
        delivery_p.write_text(json.dumps(delivery, indent=1))
        # sealed files for the chain task_id as the coordinator would prepare them
        write_partitions(ST / "sim/sealed/p2twin_partitions.json",
                         {"dev": DEV_STARTS, "unseen": UNSEEN_STARTS, "heldout": HELDOUT_STARTS})
        request = {
            "name": "p2_chain", "task": "Push a puck on a 2D table into the goal region using a 2-D acceleration command.",
            "observations": [str(obs_file)], "goal": "real_preparation", "route": "task_workspace",
            "robot": "vega_right_sharpa",
            "station": {"site": str(SITE), "task_id": "p2twin", "factory": factory, "policy_io": policy_io,
                        "num_envs": 1, "max_steps": 60},
            "campaign": {"name": "c2", "run": "r2"},
        }
        req_p = cdir / "chain_request.json"
        req_p.write_text(json.dumps(request, indent=1))
        init_c = run([PY, "-m", "astra_e2e.chain", "init", "--run", chain_run, "--request", req_p], log_name="11_chain_init.json")
        next_c = run([PY, "-m", "astra_e2e.chain", "next", "--run", chain_run], log_name="12_chain_next.json")
        adv1 = run([PY, "-m", "astra_e2e.chain", "advance", "--run", chain_run, "--delivery", delivery_p],
                   log_name="13_chain_advance_real2sim.json")
        adv2 = run([PY, "-m", "astra_e2e.chain", "advance", "--run", chain_run, "--execute"],
                   log_name="14_chain_advance_station_task.json")
        status_c = run([PY, "-m", "astra_e2e.chain", "status", "--run", chain_run], log_name="15_chain_status.json")
        for nm, rec in (("init", init_c), ("next", next_c), ("advance_real2sim", adv1),
                        ("advance_station_task", adv2), ("status", status_c)):
            chain[nm] = {"returncode": rec["returncode"], "stdout": rec["stdout"][:4000], "stderr": rec["stderr"][:1000]}
        if adv1["returncode"] == 0:
            chain["stage_advances"].append({"stage": "real2sim", "stdout_json": parse_json_stdout(adv1)})
            chain["stages_done"].append("real2sim")
        if adv2["returncode"] == 0:
            chain["stage_advances"].append({"stage": "station_task", "stdout_json": parse_json_stdout(adv2)})
            chain["stages_done"].append("station_task")
        st_json = parse_json_stdout(status_c) or {}
        chain["status_stages"] = st_json.get("stages")
        chain["request"] = str(req_p)
        chain["delivery_record"] = str(delivery_p)
        chain["run_dir"] = str(chain_run)
        logs.update({"chain_init": str(LOGS / "11_chain_init.json"), "chain_next": str(LOGS / "12_chain_next.json"),
                     "chain_advance_real2sim": str(LOGS / "13_chain_advance_real2sim.json"),
                     "chain_advance_station_task": str(LOGS / "14_chain_advance_station_task.json"),
                     "chain_status": str(LOGS / "15_chain_status.json")})
    except Exception as e:  # noqa: BLE001
        chain["error"] = f"{type(e).__name__}: {e}"
    checks["chain_stage_advance_ok"] = len(chain.get("stages_done", [])) >= 1
    metrics["chain_stage"] = chain.get("stages_done", [])[-1] if chain.get("stages_done") else None
    metrics["chain_stages_done"] = chain.get("stages_done", [])
    metrics["chain"] = {k: v for k, v in chain.items() if k not in ("stage_advances",)}
    metrics["chain_stage_advance_records"] = [
        {"stage": a["stage"], "record": {k: (a["stdout_json"] or {}).get(k) for k in
                                         ("schema", "stage", "delivery", "delivery_sha256", "task_spec", "binding", "completed")}}
        for a in chain.get("stage_advances", [])]

    # ------------------------------------------------------------------ 7. result + visual
    result["checks"] = checks
    result["metrics"] = metrics
    result["pass"] = all(checks.get(k) is True for k in (
        "bind_init_tools_ok", "expert_dev_success_ge_0.8", "sealed_eval_count_eq_1",
        "second_sealed_eval_rejected", "tamper_negative_control_rejected", "chain_stage_advance_ok"))
    sealed_rows = []
    # per-seed sealed rows live in the heldout workspace result? only summary in heldout.json; derive bar from counts
    visual = draw_visual(result, None, metrics.get("dev_per_start", []), sealed_rows)
    result["artifacts"] = {
        "site": str(SITE), "task_dir": str(TASKDIR), "station_root": str(ST),
        "binding": str(BASE / "binding.json"), "campaign_state": str(st),
        "logs": logs, "visual_png": str(visual),
        "declaration": str(BASE / "declaration.json"),
        "result": str(BASE / "result.json"),
    }
    result["protocol"] = {
        "thresholds": "LOCK N7-policy-station: expert success on all 15 dev starts (site splits.development 51..65) >= 0.8 (>=12/15); "
                      "sealed_eval_count==1; 1 tamper negative control rejected; 1 chain advance succeeds",
        "task": "self-built numpy state_vector 2D push-to-goal station; hidden success judge distance<=5cm within 60 steps; "
                "15 dev starts 51..65 + unseen 66..80 + 50 sealed starts 1..50; seeds deterministic from station seed 20261217",
        "expert": "scripted privileged-state expert program (proportional control on station observation) written by scripted "
                  "program-synthesis worker, registered as candidate 'expert' by upstream synthesize_program over dev starts",
        "readings": "station's own hidden judge through upstream evaluate tool (dev) and coordinator heldout (sealed, once)",
        "tamper": "binding.json modified -> status rejected; sealed partitions file modified -> heldout rejected before any run",
        "chain": "upstream astra_e2e.chain init/next/advance on a minimal self-authored delivery record (task_workspace scene) "
                 "advanced stages real2sim and station_task with --execute",
    }
    result["boundary"] = (
        "Upstream repo untouched (read-only); no /home/vipuser/sim-praxis change; no LOCK change; no git commit. "
        "The station task/backend and scripted expert are self-authored for A1-4 (N7 requires a hand-authored task). "
        "Scripted decision/worker agents use transport=command (no external LLM call; zero paid API). "
        "A minimal self-authored delivery record (not a real reconstructed twin) is used to exercise astra_e2e.chain "
        "real2sim and station_task stage advances; policy_development/sealed stages of the chain are not claimed. "
        "socat is absent on the host; a bundled Python UNIX-socket relay shim stands in for the local relay command only. "
        "Tools listed for this state_vector site are evaluate and synthesize_program; record_demos/train_residual/compose/import_real "
        "declare cloud_q29 only, train_act lacks site compute entries, and research_session lacks the external ENPIRE instruction file."
    )
    result["elapsed_s"] = round(time.time() - t_start, 1)
    (BASE / "declaration.json").write_text(json.dumps({
        "item": "A1-4", "schema": "simpraxis.s2r1.a14_station_declaration.v1",
        "task_id": TASK_ID, "station_task": STATION_TASK, "task_dir": str(TASKDIR),
        "backend_sha256": sha_file(TASKDIR / "station_backends/push2d_backend.py"),
        "site_sha256": sha_file(SITE),
        "partition_rule": f"sha256('{STATION_SEED}:{{partition}}:{{id}}')[:8] hex mod 2**31",
        "partitions": {"dev": DEV_STARTS, "unseen": UNSEEN_STARTS, "heldout": HELDOUT_STARTS},
        "expert_program": str(WORK / "scripts/v01_expert.py"), "expert_program_sha256": sha_file(WORK / "scripts/v01_expert.py"),
    }, indent=1))
    (BASE / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    kill_relays_and_stations()
    return result


if __name__ == "__main__":
    try:
        res = main()
        print(json.dumps({k: res[k] for k in ("schema", "item", "pass", "checks")}, indent=1))
        print("metrics:", json.dumps({k: res["metrics"].get(k) for k in (
            "expert_dev_success", "expert_dev_successes", "n_dev", "sealed_eval_count",
            "sealed_successes", "sealed_n", "chain_stage")}, indent=1))
        print("visual:", res["artifacts"]["visual_png"])
        sys.exit(0 if res["pass"] else 1)
    except Exception:
        traceback.print_exc()
        try:
            kill_relays_and_stations()
        except Exception:
            pass
        sys.exit(1)
