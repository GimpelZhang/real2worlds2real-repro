#!/usr/bin/env python3
"""Executable self-check for the reproduction playbook (P-ENV/P-HARNESS/P-PHYS/P-ACT)."""
import json, subprocess, sys
from pathlib import Path
HOST="/mnt/venvs/rsi_s2r1_host/bin/python"
BLENDER="/mnt/assets/simpraxis/rsi_s2r1/blender/blender"
FFMPEG="/mnt/assets/simpraxis/rsi_s2r1/ffmpeg/ffmpeg"
REPO=Path(__file__).resolve().parents[1]
checks={}
def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)
c=run([HOST,"-c","import real2sim_harness, astra_station, astra_e2e, torch, numpy, pxr; print('OK', torch.__version__)"])
checks["host_venv_imports"]=c.returncode==0 and "OK" in c.stdout
c=run([BLENDER,"--version"]); checks["blender_4_5_15"]=c.returncode==0 and "Blender 4.5.15" in c.stdout
c=run([FFMPEG,"-version"]); checks["ffmpeg_ge_6_1"]=c.returncode==0 and any(v in c.stdout for v in ("version 7.","version 6.1"))
c=run(["/mnt/venvs/isaac-arena/bin/python","-c","import importlib.metadata as m; print(m.version('isaacsim'))"])
checks["isaac_sim_6_2_importable"]=c.returncode==0 and "6.2" in c.stdout
checks["upstream_repo_present"]=Path("/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real/real2sim/src/real2sim_harness").is_dir()
c=run([HOST,"-m","pytest","-q",str(REPO/"tests/test_train_act_contract.py")])
checks["act_contract_tests"]=c.returncode==0
for item in ("A1-2","A1-3","A1-5","A3-1","A3-2","A3-3","A1-1","A1-4"):
    p=Path(f"/mnt/artifacts/simpraxis/rsi_s2r1/runs/{item}/result.json")
    try: checks[f"result_{item}_exists_pass"]=p.is_file() and json.loads(p.read_text()).get("pass") is True
    except Exception: checks[f"result_{item}_exists_pass"]=False
out={"schema":"simpraxis.s2r1.playbook_selfcheck.v1","ok":all(checks.values()),"checks":checks}
Path("/mnt/artifacts/simpraxis/rsi_s2r1/closeout").mkdir(parents=True,exist_ok=True)
Path("/mnt/artifacts/simpraxis/rsi_s2r1/closeout/kb_playbook_selfcheck.json").write_text(json.dumps(out,ensure_ascii=False,indent=1))
print(json.dumps(out,ensure_ascii=False,indent=1))
