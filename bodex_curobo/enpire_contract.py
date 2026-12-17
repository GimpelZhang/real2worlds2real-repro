"""ENPIRE research_session contract preflight (read-only, no real-robot runs).

Checks, against the NVlabs/ENPIRE checkout and the upstream
real2worlds2real station manifests:
  * enpire/policy/autoresearch_instruction.md present + readable + sha256,
  * ENPIRE Auto-Research Contract structure / required clauses,
  * upstream policy_development/configs/station/tools/research_session.json
    manifest (astra_station_tool_v1) + station_harness.md contract + adapter
    argv --help parse check + tool spec requirements,
  * station tool listing via upstream astra_station catalog (research_session
    listed ready; requires_files satisfied; requires_compute recorded).
No robot or station is launched and no hardware output is fabricated.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

INSTRUCTION_REL = "enpire/policy/autoresearch_instruction.md"
TOOL_MANIFEST_REL = "policy_development/configs/station/tools/research_session.json"
TOOL_SCRIPT_REL = "policy_development/tools/research_session.py"
HARNESS_DOC_REL = "policy_development/docs/station_harness.md"

REQUIRED_HEADINGS = [
    "# ENPIRE Auto-Research Contract",
    "## Required loop",
    "## Real-world sequencing",
    "## Safety and integrity",
    "## Experiment record",
]
REQUIRED_CLAUSES = [
    "falsifiable hypothesis",
    "smallest policy-side change",
    "unit tests and offline evaluation",
    "approved number of real-world trials",
    "result.json",
    "success and regression gates",
    "Preserve failed trials",
    "Never read privileged simulator state from policy code",
    "Never redefine success inside the policy",
    "credentials are always redacted",
]
REQUIRED_RECORD_FIELDS = [
    "hypothesis",
    "diff",
    "source commit",
    "resolved public configuration",
    "data/checkpoint references",
    "trial budget",
    "results",
    "decision",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def check_instruction(enpire_root: Path) -> Dict[str, Any]:
    path = Path(enpire_root) / INSTRUCTION_REL
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "read_ok": False,
        "sha256": None,
        "size_bytes": None,
        "headings_found": [],
        "headings_missing": list(REQUIRED_HEADINGS),
        "clauses_found": [],
        "clauses_missing": list(REQUIRED_CLAUSES),
        "record_fields_found": [],
        "record_fields_missing": list(REQUIRED_RECORD_FIELDS),
        "required_loop_numbered_steps": False,
        "contract_ok": False,
    }
    if not path.is_file():
        return info
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        info["read_ok"] = True
        info["sha256"] = hashlib.sha256(raw).hexdigest()
        info["size_bytes"] = len(raw)
    except Exception as exc:
        info["read_error"] = repr(exc)
        return info
    low = " ".join(text.lower().split())
    info["headings_found"] = [h for h in REQUIRED_HEADINGS if h in text]
    info["headings_missing"] = [h for h in REQUIRED_HEADINGS if h not in text]
    info["clauses_found"] = [c for c in REQUIRED_CLAUSES if " ".join(c.lower().split()) in low]
    info["clauses_missing"] = [c for c in REQUIRED_CLAUSES if " ".join(c.lower().split()) not in low]
    info["record_fields_found"] = [
        f for f in REQUIRED_RECORD_FIELDS if " ".join(f.lower().split()) in low
    ]
    info["record_fields_missing"] = [
        f for f in REQUIRED_RECORD_FIELDS if " ".join(f.lower().split()) not in low
    ]
    # Required loop numbers 1..6 under "## Required loop"
    loop_ok = True
    if "## Required loop" in text:
        loop_sec = text.split("## Required loop", 1)[1].split("## ", 1)[0]
        for n in range(1, 7):
            if f"\n{n}." not in loop_sec and f"\n{n} " not in loop_sec:
                loop_ok = False
    else:
        loop_ok = False
    info["required_loop_numbered_steps"] = loop_ok
    info["contract_ok"] = bool(
        info["read_ok"]
        and not info["headings_missing"]
        and not info["clauses_missing"]
        and not info["record_fields_missing"]
        and loop_ok
        and info["size_bytes"] > 500
    )
    return info


def check_harness_doc(upstream_root: Path) -> Dict[str, Any]:
    path = Path(upstream_root) / HARNESS_DOC_REL
    out: Dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "research_session_row": False,
        "enpire_instruction_requirement": False,
        "ok": False,
    }
    if not path.is_file():
        return out
    text = path.read_text(encoding="utf-8", errors="replace")
    out["research_session_row"] = (
        "| `research_session` | rl | all |" in text
        and "ENPIRE contract" in text
    )
    out["enpire_instruction_requirement"] = (
        "enpire/policy/autoresearch_instruction.md" in text
        and "third_party/ENPIRE" in text
        and "listed as unavailable" in text
    )
    out["ok"] = bool(out["research_session_row"] and out["enpire_instruction_requirement"])
    return out


def check_manifest_and_adapter(upstream_root: Path) -> Dict[str, Any]:
    upstream = Path(upstream_root)
    manifest_path = upstream / TOOL_MANIFEST_REL
    script_path = upstream / TOOL_SCRIPT_REL
    out: Dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "manifest_exists": manifest_path.is_file(),
        "manifest_ok": False,
        "manifest_errors": [],
        "adapter_help_ok": False,
        "adapter_help_rc": None,
        "adapter_help_output": "",
        "requires_compute": [],
        "status": None,
        "requires_files": [],
        "adapter_argv": [],
        "costs": {},
        "ok": False,
    }
    if not manifest_path.is_file():
        out["manifest_errors"].append("manifest missing")
        return out
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        out["manifest_errors"].append(f"json parse error: {exc!r}")
        return out
    errs: List[str] = []
    if m.get("schema") != "astra_station_tool_v1":
        errs.append("schema != astra_station_tool_v1")
    if m.get("id") != "research_session":
        errs.append("id != research_session")
    if m.get("family") != "rl":
        errs.append("family != rl")
    if m.get("cap_key") != "research_session":
        errs.append("cap_key != research_session")
    if m.get("status") not in ("ready", "unavailable"):
        errs.append("bad status")
    args = m.get("arguments") or {}
    if args.get("type") != "object":
        errs.append("arguments.type != object")
    req = args.get("required") or []
    for needed in ("name", "brief"):
        if needed not in req:
            errs.append(f"arguments.required missing {needed}")
    props = args.get("properties") or {}
    for pn in ("name", "brief", "candidates", "train_episodes", "evaluations", "hours"):
        if pn not in props:
            errs.append(f"arguments.properties missing {pn}")
    adapter = m.get("adapter") or {}
    argv = adapter.get("argv") or []
    if not isinstance(argv, list) or len(argv) < 2:
        errs.append("adapter.argv invalid")
    else:
        if not any(str(a).endswith("research_session.py") for a in argv):
            errs.append("adapter.argv lacks research_session.py")
        for flag in ("--binding", "--request", "--result"):
            if flag not in argv:
                errs.append(f"adapter.argv lacks {flag}")
    if not isinstance(adapter.get("timeout_seconds"), int) or adapter.get("timeout_seconds", 0) < 60:
        errs.append("adapter.timeout_seconds invalid")
    if not isinstance(m.get("costs"), dict) or "all" not in (m.get("costs") or {}):
        errs.append("costs.all missing")
    requires_files = m.get("requires_files") or []
    if "{station_root}/third_party/ENPIRE/enpire/policy/autoresearch_instruction.md" not in requires_files:
        errs.append("requires_files lacks ENPIRE instruction path")
    out["manifest_errors"] = errs
    out["manifest_ok"] = len(errs) == 0
    out["status"] = m.get("status")
    out["requires_compute"] = list(m.get("requires_compute") or [])
    out["requires_files"] = list(requires_files)
    out["adapter_argv"] = list(argv)
    out["costs"] = m.get("costs") or {}
    out["description"] = m.get("description")
    # adapter --help parse check (real subprocess; no station or robot)
    if script_path.is_file():
        env = dict(os.environ)
        env["PYTHONPATH"] = str(upstream / "policy_development/tools") + os.pathsep + env.get("PYTHONPATH", "")
        try:
            cp = subprocess.run(
                [sys.executable, str(script_path), "--help"],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
            )
            out["adapter_help_rc"] = cp.returncode
            txt = (cp.stdout or "") + (cp.stderr or "")
            out["adapter_help_output"] = txt[:1000]
            out["adapter_help_ok"] = bool(
                cp.returncode == 0
                and "--binding" in txt
                and "--request" in txt
                and "--result" in txt
            )
        except Exception as exc:
            out["adapter_help_error"] = repr(exc)
    else:
        out["manifest_errors"].append("adapter script missing")
    out["ok"] = bool(out["manifest_ok"] and out["adapter_help_ok"])
    return out


def check_station_listing(
    upstream_root: Path,
    enpire_root: Path,
    station_root: Path,
) -> Dict[str, Any]:
    """Run upstream astra_station.catalog.load/menu against a station root
    whose third_party/ENPIRE instruction file points at the ENPIRE checkout."""
    upstream = Path(upstream_root)
    station_root = Path(station_root)
    inst_src = Path(enpire_root) / INSTRUCTION_REL
    inst_dst = station_root / "third_party/ENPIRE" / INSTRUCTION_REL
    inst_dst.parent.mkdir(parents=True, exist_ok=True)
    if inst_src.is_file():
        if inst_dst.is_symlink() or inst_dst.exists():
            try:
                inst_dst.unlink()
            except Exception:
                pass
        inst_dst.symlink_to(inst_src)
    out: Dict[str, Any] = {
        "station_root": str(station_root),
        "instruction_file_at_site": str(inst_dst),
        "instruction_file_present": inst_dst.is_file(),
        "tool_listed": False,
        "listed_ready_tools": [],
        "research_session_status": None,
        "research_session_requires_compute": [],
        "research_session_requires_files": [],
        "menu_entry": None,
        "method": "upstream astra_station.catalog.load + catalog.menu",
        "error": None,
    }
    code = r'''
import json, sys
from pathlib import Path
src = Path(sys.argv[1]); repo = Path(sys.argv[2]); station_root = Path(sys.argv[3])
sys.path.insert(0, str(src))
from astra_station import catalog
site_cfg = {
    "worker_python": sys.executable,
    "station_root": str(station_root),
    "compute": {},
    "tool_code": [],
}
tools = catalog.load(repo / "policy_development/configs/station/tools", repo, site_cfg)
ready = [k for k, v in tools.items() if v["manifest"]["status"] == "ready"]
menu = {m["tool"]: m for m in catalog.menu(tools)}
rs = tools.get("research_session")
out = {
    "all_tools": sorted(tools),
    "listed_ready_tools": sorted(ready),
    "research_session_status": rs["manifest"]["status"] if rs else None,
    "research_session_status_note": rs["manifest"].get("status_note") if rs else None,
    "research_session_requires_compute": list((rs["manifest"].get("requires_compute") or [])) if rs else [],
    "research_session_requires_files": list((rs["manifest"].get("requires_files") or [])) if rs else [],
    "research_session_argv": rs["argv"] if rs else [],
    "menu_entry": menu.get("research_session"),
}
print(json.dumps(out))
'''
    cmd = [
        sys.executable,
        "-c",
        code,
        str(upstream / "policy_development/src"),
        str(upstream),
        str(station_root),
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if cp.returncode != 0:
            out["error"] = f"rc={cp.returncode}: {(cp.stderr or '')[-500:]}"
            return out
        parsed = json.loads(cp.stdout.strip().splitlines()[-1])
        out.update(parsed)
        out["tool_listed"] = bool(
            "research_session" in (parsed.get("listed_ready_tools") or [])
            and parsed.get("research_session_status") == "ready"
            and parsed.get("menu_entry") is not None
        )
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def run_enpire_preflight(
    enpire_root: Path,
    upstream_root: Path,
    station_root: Path,
    run_dir: Path,
) -> Dict[str, Any]:
    t: Dict[str, Any] = {}
    instruction = check_instruction(enpire_root)
    harness = check_harness_doc(upstream_root)
    manifest = check_manifest_and_adapter(upstream_root)
    listing = check_station_listing(upstream_root, enpire_root, station_root)

    enpire_instruction_present = bool(instruction["exists"] and instruction["read_ok"] and instruction["sha256"])
    research_session_preflight_ok = bool(
        instruction["contract_ok"] and harness["ok"] and manifest["ok"]
    )
    station_tool_listed = bool(listing["tool_listed"])
    # station_root instruction file should match ENPIRE sha256
    inst_sha_match = None
    if instruction["sha256"] and listing["instruction_file_present"]:
        inst_sha_match = sha256_file(Path(listing["instruction_file_at_site"])) == instruction["sha256"]
    return {
        "mode": "contract_preflight_only",
        "real_robot_invoked": False,
        "fake_robot_output_produced": False,
        "checks": {
            "enpire_instruction_present": enpire_instruction_present,
            "research_session_preflight_ok": research_session_preflight_ok,
            "station_tool_listed": station_tool_listed,
        },
        "enpire_instruction": instruction,
        "harness_doc": harness,
        "tool_manifest_and_adapter": manifest,
        "station_listing": listing,
        "station_root_instruction_sha_match": inst_sha_match,
        "paths": {
            "enpire_root": str(enpire_root),
            "upstream_root": str(upstream_root),
            "station_root": str(station_root),
            "instruction_path": str(Path(enpire_root) / INSTRUCTION_REL),
            "manifest_path": str(Path(upstream_root) / TOOL_MANIFEST_REL),
            "station_harness_path": str(Path(upstream_root) / HARNESS_DOC_REL),
        },
    }
