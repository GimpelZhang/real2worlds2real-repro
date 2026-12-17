import bpy, math

def build_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene["real2sim_asset_kind"] = "rigid"
    scene["real2sim_front_axis"] = "+Y"
    scene["real2sim_up_axis"] = "+Z"
    scene["real2sim_units"] = "m"
    radius = 0.040; depth = 0.085
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=radius, depth=depth, location=(0.0, 0.0, depth/2))
    body = bpy.context.active_object; body.name = "MugBody"
    mat = bpy.data.materials.new("MugGlazeCousin2"); mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.55, 0.35, 0.05, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.4
    body.data.materials.append(mat)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=radius*0.87, depth=depth, location=(0.0, 0.0, depth*0.59))
    cutter = bpy.context.active_object; cutter.name = "MugCavityCutter"
    mod = body.modifiers.new("Cavity", 'BOOLEAN'); mod.operation = 'DIFFERENCE'; mod.object = cutter
    bpy.context.view_layer.objects.active = body; bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)
    bpy.ops.mesh.primitive_torus_add(major_radius=radius*0.72, minor_radius=radius*0.18, major_segments=32, minor_segments=12,
                                     location=(radius*1.38, 0.0, depth*0.5), rotation=(math.pi/2, 0.0, 0.0))
    handle = bpy.context.active_object; handle.name = "MugHandle"; handle.data.materials.append(mat); handle.parent = body
    body["real2sim_role"] = "mug_body"; handle["real2sim_role"] = "mug_handle"
    return None
