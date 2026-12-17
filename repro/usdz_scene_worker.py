#!/usr/bin/env python3
"""Single USDZ scene probe under Isaac Sim 6.2 headless (imports after SimulationApp)."""
import json, os, sys, time
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("ACCEPT_EULA", "Y")
scene, out_dir, json_out = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "enable_cameras": True})
app_ready = time.time() - t0
import omni.usd, omni.timeline, omni.kit.app
from pxr import Usd, UsdGeom, UsdPhysics, Gf
ctx = omni.usd.get_context()
ok = ctx.open_stage(scene)
for _ in range(10):
    app.update()
st = ctx.get_stage()
# 锁内适配：threaded-water-bottle.usdz 未 author timeCode 范围，Kit 时间线单帧循环不步进；
# 为所有场景在缺范围时补 startTimeCode/endTimeCode(60) 以让 PhysX 物理步进累积。
if st.GetStartTimeCode() == st.GetEndTimeCode() or st.GetEndTimeCode() <= st.GetStartTimeCode():
    st.SetStartTimeCode(0.0)
    st.SetEndTimeCode(60.0)
prims = list(st.Traverse())
rb = [pr.GetPath().pathString for pr in prims if pr.HasAPI(UsdPhysics.RigidBodyAPI)]
cams = [pr.GetPath().pathString for pr in prims if pr.IsA(UsdGeom.Camera)]
phys = [pr.GetPath().pathString for pr in prims if pr.IsA(UsdPhysics.Scene)]
tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(30):
    app.update()
tl_time = float(tl.get_current_time())
tl.stop()
# finite transform check
cache = UsdGeom.XformCache(0.0)
finite = True
for pr in prims:
    if pr.IsA(UsdGeom.Imageable):
        m = cache.GetLocalToWorldTransform(pr)
        for i in range(4):
            for j in range(4):
                v = float(m[i][j])
                if v != v or abs(v) > 1e30:
                    finite = False
# render one keyframe with scene camera
render_ok = False
rgb_files = []
try:
    import omni.replicator.core as rep
    cam = cams[0] if cams else "/World/Camera"
    rp = rep.create.render_product(cam, (320, 240))
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=out_dir, rgb=True)
    writer.attach([rp])
    for i in range(3):
        rep.orchestrator.step(rt_subframes=1)
    import glob
    rgb_files = sorted(glob.glob(os.path.join(out_dir, "rgb_*.png")))
    render_ok = len(rgb_files) > 0
except Exception as exc:  # noqa: BLE001
    render_error = repr(exc)
res = {
    "scene": os.path.basename(scene), "scene_path": scene, "open_stage": bool(ok),
    "prims": len(prims), "rigid_bodies": len(rb), "cameras": len(cams),
    "physics_scenes": len(phys), "physics_scene_paths": phys,
    "timeline_time_s": tl_time, "transforms_finite": finite,
    "render_ok": render_ok, "rgb_files": rgb_files, "app_ready_s": round(app_ready, 2),
    "total_s": round(time.time() - t0, 2),
}
with open(json_out, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
print("USDZ_WORKER_DONE", json.dumps(res), flush=True)
app.close()
